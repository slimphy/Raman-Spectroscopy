import time

try:
    from dcam import *
    from dcamcon import *

    DCAM_AVAILABLE = True
except (ImportError, OSError):
    DCAM_AVAILABLE = False
    print("[Camera] DCAM Python module or dcamapi.dll is unavailable. Simulation can still run.")


class CameraController:
    def __init__(self):
        self.is_connected = False
        self.is_capturing = False
        self.dcam = None

    def initialize_dcam(self):
        if not DCAM_AVAILABLE:
            return False
        if Dcamapi.init():
            print("DCAM API Initialized Successfully")
            return True
        else:
            print("DCAM API Initialization Failed")
            return False

    def connect_first_available_camera(self):
        if not DCAM_AVAILABLE:
            return False

        self.dcam = Dcam(0)
        if self.dcam.dev_open():
            self.is_connected = True
            print("Hamamatsu qCMOS Camera Connected!")
            return True
        return False

    def disconnect(self):
        if self.is_connected and self.dcam:
            if self.is_capturing:
                self.stop_capture(verbose=False)
            self.dcam.dev_close()
            self.is_connected = False
            print("Camera Disconnected.")

    def uninitialize_dcam(self):
        if DCAM_AVAILABLE:
            Dcamapi.uninit()

    def start_capture(self, buffer_count=3, verbose=True):
        if self.is_connected and not self.is_capturing:
            self.dcam.buf_alloc(max(3, int(buffer_count)))
            self.dcam.cap_start()
            self.is_capturing = True
            if verbose:
                print("Live Capture Started")

    def stop_capture(self, verbose=True):
        if self.is_connected and self.is_capturing:
            try:
                self.dcam.cap_stop()
                self.dcam.buf_release()
            finally:
                self.is_capturing = False
            if verbose:
                print("Live Capture Stopped")

    def grab_frame(self, timeout_ms=1000):
        if not self.is_connected or not self.is_capturing:
            return None

        if self.dcam.wait_capevent_frameready(max(1, int(timeout_ms))):
            frame = self.dcam.buf_getlastframedata()
            return frame
        return None

    def wait_frame_ready(self, timeout_ms=1000):
        """외부 트리거 취득에서 새 프레임 완료 이벤트만 기다린다."""
        if not self.is_connected:
            return False
        return bool(self.dcam.wait_capevent_frameready(max(1, int(timeout_ms))))

    def get_transfer_info(self):
        """현재 캡처의 (최신 버퍼 인덱스, 누적 프레임 수)를 반환한다."""
        if not self.is_connected:
            return None
        info = self.dcam.cap_transferinfo()
        if info is False:
            return None
        return int(info.nNewestFrameIndex), int(info.nFrameCount)

    def get_frame_by_index(self, frame_index):
        """카메라 원형 버퍼의 지정 프레임을 복사해 반환한다."""
        if not self.is_connected:
            return None
        frame = self.dcam.buf_getframedata(int(frame_index))
        # dcam.buf_getframedata already allocates an owned ndarray and uses
        # dcambuf_copyframe; a second full sensor-frame copy is unnecessary.
        return None if frame is False else frame

    def get_min_trigger_interval(self):
        """현재 ROI/노출 설정에서 카메라가 허용하는 최소 트리거 간격(s)."""
        if not self.is_connected:
            return None
        values = []
        for prop in (DCAM_IDPROP.TIMING_MINTRIGGERINTERVAL,
                     DCAM_IDPROP.TIMING_CYCLICTRIGGERPERIOD):
            try:
                value = self.dcam.prop_getvalue(prop)
                if value is not False and float(value) > 0:
                    values.append(float(value))
            except Exception:
                pass
        return max(values) if values else None

    def homoepi_geometry(self):
        if not self.is_connected:
            return {}
        result = {}
        for name in ('BINNING', 'SUBARRAYMODE', 'SUBARRAYHSIZE', 'SUBARRAYHPOS',
                     'SUBARRAYVSIZE', 'SUBARRAYVPOS'):
            value = self.dcam.prop_getvalue(getattr(DCAM_IDPROP, name))
            if value is not False:
                result[name] = float(value)
        return result

    def grab_homoepi_frame(self, software_trigger, timeout_ms=1000):
        """A new frame only. No stale last-frame reuse on timeouts."""
        before = self.get_transfer_info()
        if before is None:
            raise RuntimeError('카메라 프레임 번호 조회 실패')
        if software_trigger and not self.dcam.cap_firetrigger():
            raise RuntimeError('카메라 소프트웨어 트리거 실패')
        deadline = time.monotonic() + timeout_ms / 1000.0
        while time.monotonic() < deadline:
            remaining = max(1, int((deadline - time.monotonic()) * 1000))
            if not self.wait_frame_ready(remaining):
                continue
            after = self.get_transfer_info()
            if after is not None and after[1] > before[1]:
                frame = self.get_frame_by_index(after[0])
                if frame is not None:
                    return frame
        raise RuntimeError('카메라 새 프레임 대기 시간 초과: 현재 XY 포인트는 재개 시 재측정합니다.')

    def set_exposure_time(self, exp_time_sec):
        if self.is_connected:
            return self.dcam.prop_setvalue(DCAM_IDPROP.EXPOSURETIME, exp_time_sec) is not False
        return False

    def set_binning(self, bin_size):
        if self.is_connected:
            self.dcam.prop_setvalue(DCAM_IDPROP.BINNING, bin_size)

    def set_roi(self, offset_y, height):
        if self.is_connected:
            self.dcam.prop_setvalue(DCAM_IDPROP.SUBARRAYMODE, 2)
            self.dcam.prop_setvalue(DCAM_IDPROP.SUBARRAYVSIZE, height)
            self.dcam.prop_setvalue(DCAM_IDPROP.SUBARRAYVPOS, offset_y)

    def set_cooler(self, state):
        if not self.is_connected:
            return
        try:
            if state:
                self.dcam.prop_setvalue(DCAM_IDPROP.SENSORCOOLER, 4.0)
                try:
                    self.dcam.prop_setvalue(DCAM_IDPROP.SENSORCOOLERFAN, 1.0)
                except Exception as fan_e:
                    pass
            else:
                self.dcam.prop_setvalue(DCAM_IDPROP.SENSORCOOLER, 1.0)
                try:
                    self.dcam.prop_setvalue(DCAM_IDPROP.SENSORCOOLERFAN, 1.0)
                except:
                    pass
            print(f"Sensor Cooler & Fan set to: {'WATER COOLING MODE (Fan OFF)' if state else 'OFF'}")
        except Exception as e:
            print(f"⚠️ 쿨러/팬 제어 실패: {e}")

    def get_temperature(self):
        if self.is_connected:
            try:
                temp = self.dcam.prop_getvalue(DCAM_IDPROP.SENSORTEMPERATURE)
                return temp
            except Exception as e:
                return None
        return None

    def set_trigger_mode(self, mode="INTERNAL"):
        if not self.is_connected:
            print("[Camera] 연결되어 있지 않아 트리거를 설정할 수 없습니다.")
            return False
        try:
            if mode == 'SOFTWARE':
                if self.dcam.prop_setvalue(DCAM_IDPROP.TRIGGERSOURCE, 3.0) is False:
                    return False
                self.dcam.prop_setvalue(DCAM_IDPROP.TRIGGERACTIVE, 1.0)
                return self.dcam.prop_getvalue(DCAM_IDPROP.TRIGGERSOURCE) == 3.0
            elif mode == "EXTERNAL":
                self.dcam.prop_setvalue(DCAM_IDPROP.TRIGGERSOURCE, 2.0)
                try:
                    self.dcam.prop_setvalue(DCAM_IDPROP.TRIGGERPOLARITY, 1.0)
                except:
                    pass
                try:
                    self.dcam.prop_setvalue(DCAM_IDPROP.TRIGGERACTIVE, 1.0)
                except:
                    pass

                time.sleep(0.5)

                actual_mode = self.dcam.prop_getvalue(DCAM_IDPROP.TRIGGERSOURCE)
                if actual_mode != 2.0:
                    print(f"⚠️ [Camera] 트리거 변경 거부됨! (현재 설정값: {actual_mode})")
                    return False

                print("[Camera] ⚡ 외부 하드웨어 트리거(EXTERNAL) 대기 모드 전환!")
                return True
            else:
                if self.dcam.prop_setvalue(DCAM_IDPROP.TRIGGERSOURCE, 1.0) is False:
                    return False
                if self.dcam.prop_getvalue(DCAM_IDPROP.TRIGGERSOURCE) != 1.0:
                    return False
                print("[Camera] 💻 내부 소프트웨어 트리거(INTERNAL) 모드 복귀!")
                return True
        except Exception as e:
            print(f"[Camera] 트리거 모드 설정 중 에러: {e}")
            return False
