"""루미 DL의 공개 진입점. 웹플레이어와 같은 인코딩 및 재검사 절차를 사용한다."""


def process_video(source, destination, analysis_mode="verify", hazard_types=None, *, report=None):
    if __package__ == "lumi11":
        from b2_video import process_b2
    else:
        from ..b2_video import process_b2

    return process_b2(
        source,
        destination,
        version="1.1",
        analysis_mode=analysis_mode,
        hazard_types=hazard_types,
        report=report,
    )
