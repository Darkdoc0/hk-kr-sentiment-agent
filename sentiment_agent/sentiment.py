"""Finance sentiment for Korean, Chinese (both scripts) and English, plus what posters say they hold.

A lexicon rather than a neural model: it runs anywhere with no key or download, gives
the same answer every time, and every score can be explained by the words that made it.
"""
from __future__ import annotations

import re

POS = {
    "ko": "상승 급등 폭등 강세 반등 돌파 신고가 호재 호실적 흑자 상향 수혜 대박 가즈아 떡상 상한가 사상최대 최대실적 "
          "서프라이즈 저평가 순매수 불기둥 날아 오른다 오를 올라 좋다 좋네 축하 기대 성장 수주",
    "zh": "上漲 上涨 大漲 大涨 飆升 飙升 急升 反彈 反弹 突破 新高 利好 強勢 强势 看好 看漲 看涨 增持 回購 回购 盈利 "
          "增長 增长 創新高 优于预期 優於預期 超預期 超预期 上調 上调 領漲 领涨 漲超 涨超 升逾 高開 高开 抄底 跑贏 "
          "走強 走强 淨買入 净买入 起飛 起飞 獲批 获批 領先 领先",
    "en": "surge soar rally jump gain beat upgrade bullish outperform rebound record-high buyback",
}
NEG = {
    "ko": "하락 급락 폭락 약세 악재 적자 하향 손실 손절 물렸 떡락 하한가 쇼크 고평가 순매도 파업 리콜 소송 우려 망했 "
          "망한 개잡주 쓰레기 사기 던져 내려간 떨어 빠진다 빠지 한숨 지옥 개미지옥 설거지 거품 부진 위기 답없 조졌 나락 하락장 역대급하락",
    "zh": "下跌 大跌 暴跌 急跌 跌超 跌逾 跌穿 新低 利空 弱勢 弱势 看淡 看空 減持 减持 虧損 亏损 下滑 下調 下调 低開 低开 "
          "低於預期 低于预期 領跌 领跌 蟹貨 仆街 蝕 淨賣出 净卖出 召回 調查 调查 罰款 罚款 訴訟 诉讼 裁員 裁员 走弱 "
          "停止營運 抄襲 車禍 撞 起火 擔憂 担忧 制裁 處罰 处罚",
    "en": "plunge slump tumble drop fall miss downgrade bearish underperform lawsuit recall probe loss layoffs",
}
# A negator directly before the word flips it ("안 오른다", "未能突破").
NEGATORS = {"ko": r"(?:안|못)\s*", "zh": r"(?:不|未|沒有|没有|無法|无法|未能|難以|难以)", "en": r"(?:not|no|never)\s+"}
# Korean and Chinese also flip a word afterwards ("상승불가", "악재 해소").
AFTER = {"ko": r"\s?(?:불가|못|않|안\s?되|해소|멈)", "zh": r"(?:乏力|無望|无望|解除|收窄)", "en": r"(?!)"}

LONG = {"ko": r"매수했|샀다|샀어|샀음|담았|줍줍|보유\s?중|물타기|평단|존버|풀매수|홀딩|들고\s?있",
        "zh": r"買入|买入|加倉|加仓|揸住|揸緊|持有|抄底|做多|撈底|增持"}
SHORT = {"ko": r"매도했|팔았|손절|익절|전량\s?매도|공매도|인버스|다\s?던졌|털었",
         "zh": r"賣出|卖出|沽出|沽空|減倉|减仓|清倉|清仓|止蝕|止损|做空|減持|减持"}


def _compile(words: dict[str, str]) -> dict[str, re.Pattern]:
    out = {}
    for lang, w in words.items():
        alt = "|".join(sorted(map(re.escape, w.split()), key=len, reverse=True))
        out[lang] = re.compile(rf"(?P<neg>{NEGATORS[lang]})?(?:{alt})(?P<after>{AFTER[lang]})?" if lang != "en"
                               else rf"\b(?P<neg>{NEGATORS[lang]})?(?:{alt})(?:s|es|ed|ped)?(?P<after>{AFTER[lang]})?\b", re.I)
    return out


_POS, _NEG = _compile(POS), _compile(NEG)


def score(text: str) -> float:
    """-1 (bearish) to +1 (bullish). 0 when the text carries no known signal."""
    pos = neg = 0
    for table, is_pos in ((_POS, True), (_NEG, False)):
        for pattern in table.values():
            for m in pattern.finditer(text):
                if is_pos != (bool(m["neg"]) != bool(m["after"])):
                    pos += 1
                else:
                    neg += 1
    # +1 in the denominator: one lone keyword is weaker evidence than several that agree.
    return (pos - neg) / (pos + neg + 1)


_UP, _DOWN = "涨漲升", "跌"


def score_about(text: str, keywords: tuple[str, ...]) -> float:
    """Score only what a text says about one asset.

    Market round-ups name a dozen companies. A stated move for this asset ("腾讯涨3.3%")
    settles it; otherwise only the sentences naming it count.
    """
    names = "|".join(re.escape(k) for k in keywords)
    move = re.search(rf"(?:{names})[^，,、。；;%\n]{{0,14}}?([{_UP}{_DOWN}])[^，,、。；;%\n\d]{{0,3}}\d+(?:\.\d+)?%", text, re.I)
    if move:
        return 0.5 if move[1] in _UP else -0.5
    parts = [p for p in re.split(r"[。；;！!？?\n]|(?<=[다요])\.\s|\.\s(?=[A-Z])", text) if re.search(names, p, re.I)]
    return score(" ".join(parts))


def position(text: str, lang: str) -> int:
    """+1 the poster describes buying/holding, -1 selling/shorting, 0 neither or both."""
    return int(bool(re.search(LONG[lang], text))) - int(bool(re.search(SHORT[lang], text)))


def label(x: float, band: float = 0.05) -> str:
    return "Bullish" if x > band else "Bearish" if x < -band else "Neutral"
