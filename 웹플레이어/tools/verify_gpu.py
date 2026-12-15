"""Windows에서 DL 영상을 한 편씩 검사하고 하위 인코더에도 같은 CPU 한도를 적용한다."""
import argparse
import ctypes
import os
import sys
from ctypes import wintypes
from pathlib import Path

CPU_PERCENT = 5
CPU_RATE_INFORMATION = 15
ENABLE_HARD_CAP = 0x01 | 0x04
ERROR_ALREADY_EXISTS = 183


class CpuRate(ctypes.Structure):
    _fields_ = [("flags", wintypes.DWORD), ("rate", wintypes.DWORD)]


def limit_job():
    """자식 프로세스를 포함해 하나의 작업에 할당되는 CPU 비율을 제한한다."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)

    def bind(name, result, *args):
        fn = getattr(kernel, name)
        fn.argtypes, fn.restype = args, result
        return fn

    handle = wintypes.HANDLE
    pointer = ctypes.c_void_p
    create = bind("CreateJobObjectW", handle, pointer, wintypes.LPCWSTR)
    assign = bind("AssignProcessToJobObject", wintypes.BOOL, handle, handle)
    process = bind("GetCurrentProcess", handle)
    common = (handle, ctypes.c_int, pointer, wintypes.DWORD)
    configure = bind("SetInformationJobObject", wintypes.BOOL, *common)
    query = bind("QueryInformationJobObject", wintypes.BOOL, *common, pointer)
    priority = bind("SetPriorityClass", wintypes.BOOL, handle, wintypes.DWORD)
    job = create(None, r"Local\LumiDL12Limited")
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    if ctypes.get_last_error() == ERROR_ALREADY_EXISTS:
        raise RuntimeError("다른 DL 검증 작업이 실행 중입니다.")
    rate = CpuRate(ENABLE_HARD_CAP, CPU_PERCENT * 100)
    if not configure(job, CPU_RATE_INFORMATION, ctypes.byref(rate), ctypes.sizeof(rate)):
        raise ctypes.WinError(ctypes.get_last_error())
    if not assign(job, process()) or not priority(process(), 0x4000):
        raise ctypes.WinError(ctypes.get_last_error())
    actual = CpuRate()
    if not query(job, CPU_RATE_INFORMATION, ctypes.byref(actual), ctypes.sizeof(actual), None):
        raise ctypes.WinError(ctypes.get_last_error())
    if actual.flags != rate.flags or actual.rate != rate.rate:
        raise RuntimeError("CPU 한도를 확인하지 못했습니다.")
    # 실행 중에만 단일 작업 잠금을 유지한다. 프로세스 종료 시 Windows가 해제한다.
    return job


def verify(videos, output):
    limit_job()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "OPENCV_FFMPEG_THREADS", "OMP_THREAD_LIMIT"):
        os.environ[key] = "1"
    os.environ.update(LUMI_B2_DEVICE="cuda", OMP_WAIT_POLICY="PASSIVE", KMP_BLOCKTIME="0")
    os.environ.setdefault("LUMI_JOB_TIMEOUT", "14400")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
    import cv2
    import numpy as np
    import torch
    import b2_video
    from DL import lumi11_masks
    from DL.partial import natural

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA를 사용할 수 없어 검증을 중단했습니다.")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    load = lumi11_masks.load_engine
    cpu_dim = natural.dim

    def load_cuda(device):
        engine, options, labels = load(device)
        torch.set_num_threads(1)
        if options["device"] != "cuda":
            raise RuntimeError("DL 엔진이 CUDA를 선택하지 않았습니다.")
        return engine, options, labels

    @torch.inference_mode()
    def gpu_dim(frame, alpha, amount, *, highlights=True):
        if amount <= 0 or not alpha.any():
            return frame
        rgb = torch.as_tensor(frame, device="cuda")
        mask = torch.as_tensor(alpha, device="cuda")
        if highlights:
            levels = np.arange(256, dtype=np.float32) / 255
            ceiling = max(.05, 1. - float(amount))
            curve = (1. + (ceiling ** -4 - 1.) * levels**4) ** -.25
            table = torch.as_tensor(curve, device="cuda")
            gain = 1. - mask * (1. - table[rgb.amax(-1).long()])
        else:
            gain = 1. - mask * float(amount)
        return torch.round(rgb * gain.unsqueeze(-1)).to(torch.uint8).cpu().numpy()

    # 검증 프로세스에만 연산 장치와 스레드 설정을 적용한다.
    try:
        lumi11_masks.load_engine = load_cuda
        natural.dim = gpu_dim
        for video in videos:
            source = video.resolve(strict=True)
            target = output / source.name / "processed.mp4"
            target.parent.mkdir(parents=True, exist_ok=False)
            result = b2_video.process_b2(str(source), str(target), "1.1", "verify")
            passed = result.get("kind") == "video" and result.get("verified_strengths")
            print(source.name, "통과" if passed else "미통과", flush=True)
    finally:
        lumi11_masks.load_engine = load
        natural.dim = cpu_dim


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args.videos, args.output)

