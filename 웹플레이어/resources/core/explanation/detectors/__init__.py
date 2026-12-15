"""탐지기 어댑터. 위험 판정은 이 계층(CNN, vendor LUMI 엔진)만 한다.

이 패키지와 base·vendor_adapter·cnn_adapter·merge는 메인 환경에서 import한다(torch 없음).
models_8class·cnn_worker는 torch가 있는 검출 전용 Python(detector_python(), LUMI_DETECTOR_PYTHON → LUMI_B2_PYTHON)에서만 import한다.
"""
