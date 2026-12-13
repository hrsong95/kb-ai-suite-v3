"""Global configuration for the KB Banking AI Suite research prototype.

All paths are built with pathlib so the app runs the same way on Windows and Linux.
"""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SEED_DIR = DATA_DIR / "seed"
EXTERNAL_DIR = DATA_DIR / "external"
RESULTS_DIR = DATA_DIR / "results"
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

# The database location can be overridden (used by the automated tests).
DB_PATH = Path(os.environ.get("KB_AI_SUITE_DB", str(DATA_DIR / "kb_ai_suite.db")))

APP_NAME = "KB Banking AI Suite"
APP_SUBTITLE = "정기예금 초개인화 넛지 · 선제적 AI 금융비서"
DISCLAIMER_SHORT = "KAIST 연구용 프로토타입 · 실제 KB국민은행 서비스 아님 · 가상 데이터 사용 · 실제 거래·메시지 발송 없음"

DISCLAIMER = (
    "KAIST Finance MBA 연구용 프로토타입입니다. 실제 KB국민은행 서비스가 아니며 KB국민은행과 무관합니다. "
    "고객·거래·상품·금리 데이터는 모두 시연용 가상 데이터이며, 실제 금융거래나 고객 메시지 발송은 일어나지 않습니다."
)

# Synthetic data generation
RANDOM_SEED = 20261212
N_CUSTOMERS = 300

# Simulation clock (virtual time, NOT real-time monitoring)
SIM_START_DATE = date(2026, 12, 14)
SIM_MAX_WEEKS = 52
SIM_START_INDEX = 2.50  # virtual market-rate index (%), research assumption for the demo

# Interest tax applied to deposit interest in Korea (income tax 14% + local income tax 1.4%)
INTEREST_TAX_RATE = 0.154

# Research assumptions used by the rule-based analysis (shown on screen as "연구진 가정")
EMERGENCY_RESERVE_MONTHS = 3          # months of spending kept liquid before "idle funds"
MIN_IDLE_FUNDS_FOR_OFFER = 3_000_000  # KRW, minimum idle funds before a deposit offer is made
MATURITY_WINDOW_DAYS = 30             # auto-engine trigger window before deposit maturity
INFLOW_SURGE_RATIO = 1.5              # last-month inflow vs. prior average

DEPOSIT_TERMS = [1, 3, 6, 12, 24, 36]

# Long-term idle funds: idle funds must have stayed above MIN_IDLE_FUNDS_FOR_OFFER for this many months
IDLE_PERSIST_MONTHS = 3
# Proactive engine (virtual weekly scan) — bank-initiated drafts always need staff approval
IDLE_NUDGE_MIN = 10_000_000           # idle-fund drafts only above this amount
AUTO_IDLE_DRAFTS_PER_WEEK = 3         # cap on new idle-fund drafts per simulated week (review workload)
# Customer-requested monitoring
DEFAULT_MATURITY_ALERT_DAYS = 7
BETTER_PRODUCT_MIN_IMPROVEMENT = 0.10  # %p improvement that counts as "a better product"
WATCH_RATE_CHANGE_MIN = 0.10           # %p change of a watched product's base rate that triggers an alert
# Customer main screen: "오늘의 맞춤 금융 제안" (version 3)
PROPOSAL_VALID_DAYS = 28               # a proposal stays on the main screen for this many virtual days
SNOOZE_DAYS = 7                        # "나중에 보기" hides a card for this many virtual days
MAX_HOME_PROPOSALS = 3                 # cards shown on the main screen (the rest stay in the inbox)

# Early termination of the VIRTUAL products (research assumption, not a real product term):
# (elapsed months lower bound, multiplier of the contracted base rate); below 1 month a flat 0.10% applies.
EARLY_TERMINATION_FLAT_RATE = 0.10
EARLY_TERMINATION_SCHEDULE = [(1, 0.20), (3, 0.40), (6, 0.60), (9, 0.80)]
