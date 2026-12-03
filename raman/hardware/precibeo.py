"""Precibeo XYZ 피에조 컨트롤러 (RTsetup stage_controller.py에서 그대로 가져옴).

ASCII 명령: GT(절대 이동) MR(상대) SP(속도) RP(위치) RI/IN(기준) TO(위치 트리거) SH(정지).
"""
import serial
import time
import threading
import re
import math
import logging
import faulthandler

_LOG = logging.getLogger(__name__)


class PiezoController:
    def __init__(self, port='COM3', baudrate=115200, simulate=False):
        self.port = port
        self.baudrate = baudrate
        self.simulate = simulate
        self.serial_conn = None
        self.is_connected = False
        self.last_error = ""
        self._port_cleanup_thread = None

        self.lock = threading.RLock()

        self.offset_x = 0.0
        self.offset_y = 0.0
        self.offset_z = 0.0

        self.hard_x = 0.0
        self.hard_y = 0.0
        self.hard_z = 0.0

        self.logical_x = 0.0
        self.logical_y = 0.0
        self.logical_z = 0.0

    def connect(self, port_name=None):
        if self._port_cleanup_thread is not None and self._port_cleanup_thread.is_alive():
            self.last_error = "이전 직렬 포트 해제가 진행 중입니다. USB 연결/드라이버 상태를 확인하세요."
            _LOG.error(self.last_error)
            return False
        if port_name:
            self.port = port_name

        if self.simulate:
            self.is_connected = True
            print("[Simulate] 가상 연결됨")
            return True

        try:
            self.serial_conn = serial.Serial(self.port, self.baudrate, timeout=0.1, write_timeout=0.5)
            self.is_connected = True
            time.sleep(0.1)
            if self.serial_conn.in_waiting:
                self.serial_conn.read_all()
            print(f"Connected to {self.port}")
            self.read_position()
            if not self.is_connected:
                return False
            self.last_error = ""
            return True
        except Exception as e:
            self.last_error = str(e)
            self.is_connected = False
            _LOG.exception("Stage connection failed: port=%s", self.port)
            self._release_port_async()
            return False

    def _release_port_async(self):
        """A broken Windows serial driver's CloseHandle may never return."""
        connection = self.serial_conn
        self.serial_conn = None
        self.is_connected = False
        if connection is None:
            return

        def report_stall():
            _LOG.error("Serial port cleanup still blocked after 10s: %s", self.port)
            try:
                from ..log import dump_stacks
                dump_stacks("serial cleanup blocked")
            except Exception:
                _LOG.exception("Could not dump serial cleanup stack")

        def close_port():
            _LOG.info("Serial port cleanup started: %s", self.port)
            watchdog = threading.Timer(10, report_stall)
            watchdog.daemon = True
            watchdog.start()
            try:
                connection.close()
            except Exception:
                _LOG.exception("Serial port cleanup failed: %s", self.port)
            else:
                _LOG.info("Serial port cleanup completed: %s", self.port)
            finally:
                watchdog.cancel()

        self._port_cleanup_thread = threading.Thread(
            target=close_port, name=f"SerialCleanup-{self.port}", daemon=True)
        self._port_cleanup_thread.start()

    def disconnect(self):
        self._release_port_async()
        print("Disconnected")

    def send_command(self, command, wait_for_ack=True, timeout=None):
        if not self.simulate and self.is_connected:
            with self.lock:
                try:
                    # 매 명령마다 PurgeComm을 부르지 않는다. Windows의
                    # reset_input_buffer()는 PURGE_RXABORT를 포함하고, Z 도착
                    # 폴링이 초당 수십 번 이 경로를 지나면 드라이버가 흔들린다.
                    # 정상 상태에서는 지울 바이트도 없으므로, 남은 것이 있을
                    # 때만 지운다(in_waiting은 훨씬 가벼운 조회다).
                    if self.serial_conn.in_waiting:
                        self.serial_conn.reset_input_buffer()

                    cmd_str = f"{command}\r\n"
                    self.serial_conn.write(cmd_str.encode('ascii'))
                    self.serial_conn.flush()

                    if wait_for_ack:
                        start_time = time.time()
                        response = ""
                        response_timeout = 0.15 if timeout is None else max(0.01, float(timeout))
                        while (time.time() - start_time) < response_timeout:
                            if self.serial_conn.in_waiting:
                                chunk = self.serial_conn.read(self.serial_conn.in_waiting).decode('ascii', errors='ignore')
                                response += chunk
                                if '\n' in chunk or '\r' in chunk:
                                    break
                            time.sleep(0.005)
                        result = response.strip()
                        self.last_error = ""
                        return result
                    self.last_error = ""
                except (serial.SerialException, OSError) as e:
                    self.last_error = str(e)
                    self.is_connected = False
                    _LOG.exception("Stage command failed: port=%s command=%r", self.port, command)
                    self._release_port_async()
                except Exception as e:
                    self.last_error = str(e)
                    print(f"Command Error: {e}")
        return ""

    def query_axis_position(self, axis_label, timeout=0.5):
        """Return (logical_position, raw_response) without cached fallback."""
        axis_label = str(axis_label).lower()
        if axis_label not in ('x', 'y', 'z'):
            raise ValueError(f"Invalid stage axis: {axis_label}")
        if self.simulate:
            return float(getattr(self, f'logical_{axis_label}', 0.0)), "SIM"

        response = self.send_command(
            f"RP {axis_label}", wait_for_ack=True, timeout=timeout)
        if not response:
            return None, response

        match = re.search(
            rf'{axis_label}[:\s]*([-+]?\d+(?:\.\d+)?)',
            response, re.IGNORECASE)
        value = None
        if match:
            value = float(match.group(1))
        else:
            numbers = re.findall(r'[-+]?\d+(?:\.\d+)?', response)
            if numbers:
                value = float(numbers[-1])
        if value is None:
            return None, response

        setattr(self, f'hard_{axis_label}', value)
        logical_value = value - getattr(self, f'offset_{axis_label}')
        setattr(self, f'logical_{axis_label}', logical_value)
        return logical_value, response

    def command_z_fast(self, target):
        """Homoepi only: submit GT without ACK, flush polling, or arrival reads."""
        target = float(target)
        if not math.isfinite(target):
            raise ValueError('Z target must be finite')
        if self.simulate:
            self.logical_z = target
            self.hard_z = target + self.offset_z
            return
        with self.lock:
            if not self.is_connected or self.serial_conn is None:
                raise RuntimeError('Precibeo Z 연결이 끊어졌습니다.')
            try:
                pending = self.serial_conn.in_waiting
                if pending:
                    self.serial_conn.read(pending)  # drain old GT acknowledgements
                command = f'GT z{target + self.offset_z:.3f}\r\n'.encode('ascii')
                if self.serial_conn.write(command) != len(command):
                    raise serial.SerialTimeoutException('Incomplete Z command write')
            except (serial.SerialException, OSError) as exc:
                self.last_error = str(exc)
                self.disconnect()
                raise RuntimeError(f'Precibeo Z 송신 실패: {exc}') from exc
            # This is commanded position only; no encoder read occurred.
            self.logical_z = target

    def prepare_homoepi(self):
        response = self.send_command('RI z', wait_for_ack=True, timeout=1.0)
        if not self.simulate and not re.search(r'z\s*1', response or '', re.I):
            raise RuntimeError(f'Z Reference 확인 실패: {response!r}; {self.last_error}')

    def start_homoepi_point(self, x, y, z):
        self.move_to_logical(x, y, self.logical_z, wait_ack=True)
        self.command_z_fast(z)

    def move_axis_to_logical(self, axis_label, target, timeout=0.5):
        """Send one-axis absolute GT command; position cache updates on RP only."""
        axis_label = str(axis_label).lower()
        if axis_label not in ('x', 'y', 'z'):
            raise ValueError(f"Invalid stage axis: {axis_label}")
        target = float(target)
        if self.simulate:
            setattr(self, f'logical_{axis_label}', target)
            setattr(self, f'hard_{axis_label}',
                    target + getattr(self, f'offset_{axis_label}'))
            return "SIM"
        absolute_target = target + getattr(self, f'offset_{axis_label}')
        return self.send_command(
            f"GT {axis_label}{absolute_target:.3f}",
            wait_for_ack=True, timeout=timeout)

    def check_is_indexed(self):
        res = self.send_command("RI x y z", wait_for_ack=True)
        if res:
            match = re.search(r'x(\d).*y(\d).*z(\d)', res, re.IGNORECASE)
            if match:
                status = [int(v) for v in match.groups()]
                return all(s == 1 for s in status)
        return False

    def find_index(self):
        self.send_command("IN x y z", wait_for_ack=True)
        print("[Stage] Index(물리적 영점) 찾기 동작 시작...")

    def read_position(self):
        self.hard_x = self._query_single_axis('x')
        self.hard_y = self._query_single_axis('y')
        self.hard_z = self._query_single_axis('z')
        return self.get_logical_position()

    def _query_single_axis(self, axis_label):
        cmd = f"RP {axis_label}"
        response = self.send_command(cmd, wait_for_ack=True)
        if response:
            match = re.search(rf'{axis_label}[:\s]*([-\d\.]+)', response, re.IGNORECASE)
            if match:
                return float(match.group(1))
            else:
                nums = re.findall(r'[-\d\.]+', response)
                for n in nums:
                    try:
                        if n.count('.') <= 1 and n != '.':
                            return float(n)
                    except ValueError:
                        continue
        return getattr(self, f'hard_{axis_label}', 0.0)

    def get_logical_position(self):
        self.logical_x = self.hard_x - self.offset_x
        self.logical_y = self.hard_y - self.offset_y
        self.logical_z = self.hard_z - self.offset_z
        return (self.logical_x, self.logical_y, self.logical_z)

    def set_zero(self):
        self.read_position()
        self.offset_x = self.hard_x
        self.offset_y = self.hard_y
        self.offset_z = self.hard_z

    def set_speed(self, speed):
        self.send_command(f"SP x{speed:.3f} y{speed:.3f} z{speed:.3f}")

    def move_relative(self, dx, dy, dz):
        parts = ["MR"]
        if dx != 0: parts.append(f"x{dx:.3f}")
        if dy != 0: parts.append(f"y{dy:.3f}")
        if dz != 0: parts.append(f"z{dz:.3f}")
        if len(parts) > 1:
            self.send_command(" ".join(parts))

    def move_absolute(self, x, y, z):
        abs_x = x + self.offset_x
        abs_y = y + self.offset_y
        abs_z = z + self.offset_z
        self.send_command(f"GT x{abs_x:.3f} y{abs_y:.3f} z{abs_z:.3f}")

    def move_to_logical(self, target_x, target_y, target_z, wait_ack=False):
        abs_target_x = target_x + self.offset_x
        abs_target_y = target_y + self.offset_y
        abs_target_z = target_z + self.offset_z

        parts = ["GT"]
        if target_x != self.logical_x: parts.append(f"x{abs_target_x:.3f}")
        if target_y != self.logical_y: parts.append(f"y{abs_target_y:.3f}")
        if target_z != self.logical_z: parts.append(f"z{abs_target_z:.3f}")

        self.logical_x = target_x
        self.logical_y = target_y
        self.logical_z = target_z

        if len(parts) > 1:
            cmd = " ".join(parts)
            self.send_command(cmd, wait_for_ack=wait_ack)

    def set_trigger_out(self, axis='x', value='0.0'):
        cmd = f"TO {axis}{value}"
        self.send_command(cmd, wait_for_ack=True)
        print(f"[Stage] Trigger Out 설정 완료: {cmd}")

    def stop_motion(self):
        self.send_command("SH x y z")

    def get_position(self):
        return self.get_logical_position()
