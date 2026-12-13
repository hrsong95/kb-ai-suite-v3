"""Evidence-type registry.

Every number shown in the app is tagged with one of these evidence types so that readers can
tell disclosed facts, literature values, model outputs, assumptions and synthetic demo data apart.
"""
from __future__ import annotations

from html import escape

# code -> (Korean label, text color, background color, description)
EVIDENCE_TYPES: dict[str, tuple[str, str, str, str]] = {
    "DISCLOSURE": ("실제 공시자료", "#1F5F3A", "#E3F2E8", "금융감독원·한국은행·은행 공시 등 공개된 실제 자료"),
    "BENCHMARK": ("외부 벤치마크", "#1E4E8C", "#E4EDF9", "JPMorgan, DBS 등 해외 은행의 공개 사례"),
    "LITERATURE": ("선행연구", "#5B3E8F", "#EEE7F8", "학술 논문·보고서의 실증 결과"),
    "EXPERIMENT": ("자체 실험 및 실측", "#0F5C63", "#DFF2F3", "연구진이 직접 수행한 테스트·실험·측정"),
    "MODEL": ("모델 분석 결과", "#7A3B12", "#FBEADD", "실제 데이터로 학습·검증한 모델의 출력"),
    "ASSUMPTION": ("연구진 가정", "#7A5A00", "#FFF2C7", "근거 확보 전 연구진이 설정한 가정값"),
    "SYNTHETIC": ("시연용 가상 데이터", "#555555", "#ECECEC", "기능 시연을 위해 생성한 가상의 데이터"),
}


def evidence_label(code: str) -> str:
    return EVIDENCE_TYPES.get(code, (code, "", "", ""))[0]


def evidence_badge(code: str) -> str:
    """Return a small inline HTML badge for an evidence type."""
    label, fg, bg, desc = EVIDENCE_TYPES.get(code, (code, "#555", "#eee", ""))
    return (
        f'<span class="ev-badge" title="{escape(desc)}" '
        f'style="color:{fg};background:{bg};border-color:{fg}33">{escape(label)}</span>'
    )


def evidence_options() -> list[str]:
    return list(EVIDENCE_TYPES.keys())
