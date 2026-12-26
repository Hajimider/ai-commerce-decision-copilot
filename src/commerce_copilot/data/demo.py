"""Deterministic 9-table Olist-isomorphic synthetic dataset generator (seed=2026)."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEMO_SEED = 2026
DEMO_AS_OF = datetime(2026, 5, 31, 23, 59, 59)

CUSTOMER_STATES = ["SP", "RJ", "MG", "RS", "PR", "BA", "SC", "PE", "CE", "GO"]
STATE_PROBS = [0.34, 0.14, 0.12, 0.08, 0.07, 0.07, 0.05, 0.05, 0.04, 0.04]
STATE_DELAY_LOGIT = {
    "SP": -0.65,
    "RJ": 0.70,
    "MG": -0.15,
    "RS": 0.15,
    "PR": -0.25,
    "BA": 0.60,
    "SC": -0.10,
    "PE": 0.75,
    "CE": 0.65,
    "GO": 0.05,
}

SELLER_STATES = ["SP", "MG", "PR", "RJ", "SC", "RS"]
SELLER_STATE_PROBS = [0.56, 0.12, 0.10, 0.09, 0.07, 0.06]

CATEGORY_TRANSLATIONS = [
    ("cama_mesa_banho", "bed_bath_table"),
    ("beleza_saude", "health_beauty"),
    ("esporte_lazer", "sports_leisure"),
    ("informatica_acessorios", "computers_accessories"),
    ("moveis_decoracao", "furniture_decor"),
    ("utilidades_domesticas", "housewares"),
    ("relogios_presentes", "watches_gifts"),
    ("telefonia", "telephony"),
    ("automotivo", "auto"),
    ("brinquedos", "toys"),
]

CATEGORY_DELAY_LOGIT = {
    "bed_bath_table": 0.10,
    "health_beauty": -0.20,
    "sports_leisure": -0.15,
    "computers_accessories": 0.25,
    "furniture_decor": 0.55,
    "housewares": 0.05,
    "watches_gifts": 0.15,
    "telephony": -0.10,
    "auto": 0.20,
    "toys": 0.00,
    "UNKNOWN": 0.30,
}

CATEGORY_PRICE_BASE = {
    "bed_bath_table": 115.0,
    "health_beauty": 95.0,
    "sports_leisure": 130.0,
    "computers_accessories": 165.0,
    "furniture_decor": 190.0,
    "housewares": 85.0,
    "watches_gifts": 210.0,
    "telephony": 145.0,
    "auto": 155.0,
    "toys": 75.0,
    "UNKNOWN": 90.0,
}

# 16 full natural months: 2025-01 through 2026-04 (supports MoM, YoY, and 4-way temporal split)
DEMO_MONTHS: tuple[tuple[int, int], ...] = (
    (2025, 1),
    (2025, 2),
    (2025, 3),
    (2025, 4),
    (2025, 5),
    (2025, 6),
    (2025, 7),
    (2025, 8),
    (2025, 9),
    (2025, 10),
    (2025, 11),
    (2025, 12),
    (2026, 1),
    (2026, 2),
    (2026, 3),
    (2026, 4),
)


def _month_days(year: int, month: int) -> int:
    next_month = datetime(year + 1, 1, 1) if month == 12 else datetime(year, month + 1, 1)
    return (next_month - datetime(year, month, 1)).days


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0))))


def generate_demo_tables(
    seed: int = DEMO_SEED,
    orders_per_month: int = 200,
) -> dict[str, pd.DataFrame]:
    """Generate isomorphic 9 Olist tables covering 16 full calendar months.

    Covers:
    - Multi-item orders (including multi-seller orders)
    - Missing-item orders (0 GMV edge case)
    - Multi-payment sequential splits
    - Multi-review orders
    - Duplicate zip code prefixes in geolocation (non-fanout test)
    - Cross-month deliveries, late & on-time orders, undelivered/canceled/inconsistent rows
    - Missing / untranslated product categories mapped to UNKNOWN
    """
    rng = np.random.default_rng(seed)

    # 1. Category translation
    cat_trans_rows = [
        {
            "product_category_name": pt,
            "product_category_name_english": en,
        }
        for pt, en in CATEGORY_TRANSLATIONS
    ]
    df_translation = pd.DataFrame(cat_trans_rows)

    # 2. Sellers (80 sellers)
    n_sellers = 80
    seller_states = rng.choice(SELLER_STATES, size=n_sellers, p=SELLER_STATE_PROBS)
    sellers_rows: list[dict[str, Any]] = []
    for i in range(n_sellers):
        st = str(seller_states[i])
        zip_prefix = f"{10000 + (i % 25) * 100:05d}"
        sellers_rows.append(
            {
                "seller_id": f"sel_{i:04d}",
                "seller_zip_code_prefix": zip_prefix,
                "seller_city": f"city_{st.lower()}_{i % 5}",
                "seller_state": st,
            }
        )
    df_sellers = pd.DataFrame(sellers_rows)
    seller_state_map = dict(zip(df_sellers["seller_id"], df_sellers["seller_state"], strict=True))

    # 3. Products (240 products, including missing category and untranslated category)
    n_products = 240
    pt_names = [pt for pt, _ in CATEGORY_TRANSLATIONS]
    products_rows: list[dict[str, Any]] = []
    product_en_map: dict[str, str] = {}
    for i in range(n_products):
        if i % 40 == 0:
            pt_cat = None
            en_cat = "UNKNOWN"
        elif i % 40 == 1:
            pt_cat = "categoria_sem_traducao"
            en_cat = "UNKNOWN"
        else:
            idx = int(rng.integers(0, len(pt_names)))
            pt_cat = pt_names[idx]
            en_cat = CATEGORY_TRANSLATIONS[idx][1]
        pid = f"prod_{i:04d}"
        product_en_map[pid] = en_cat
        products_rows.append(
            {
                "product_id": pid,
                "product_category_name": pt_cat,
                "product_name_lenght": float(rng.integers(20, 65)),
                "product_description_lenght": float(rng.integers(120, 900)),
                "product_photos_qty": float(rng.integers(1, 6)),
                "product_weight_g": float(rng.integers(200, 8000)),
                "product_length_cm": float(rng.integers(12, 60)),
                "product_height_cm": float(rng.integers(5, 40)),
                "product_width_cm": float(rng.integers(10, 50)),
            }
        )
    df_products = pd.DataFrame(products_rows)

    # 4. Geolocation (intentionally contains duplicate zip prefixes: 4 rows per zip)
    geo_rows: list[dict[str, Any]] = []
    for z in range(30):
        zip_prefix = f"{10000 + z * 100:05d}"
        st = CUSTOMER_STATES[z % len(CUSTOMER_STATES)]
        for dup in range(4):
            geo_rows.append(
                {
                    "geolocation_zip_code_prefix": zip_prefix,
                    "geolocation_lat": round(-23.5 + z * 0.2 + dup * 0.002, 6),
                    "geolocation_lng": round(-46.6 + z * 0.15 - dup * 0.002, 6),
                    "geolocation_city": f"city_{st.lower()}_{z % 5}",
                    "geolocation_state": st,
                }
            )
    df_geolocation = pd.DataFrame(geo_rows)

    # 5-9. Customers, Orders, Order Items, Payments, Reviews
    customers_rows: list[dict[str, Any]] = []
    orders_rows: list[dict[str, Any]] = []
    items_rows: list[dict[str, Any]] = []
    payments_rows: list[dict[str, Any]] = []
    reviews_rows: list[dict[str, Any]] = []

    order_seq = 0
    for _month_idx, (year, month) in enumerate(DEMO_MONTHS):
        days_in_month = _month_days(year, month)
        # Slight seasonality in monthly volume (higher in Nov/Dec and spring growth)
        season_mult = 1.18 if month in (11, 12) else (1.06 if year == 2026 else 1.0)
        n_month_orders = int(round(orders_per_month * season_mult))

        # Slight state mix & delay regime shift in 2026-03 and 2026-04 for clear Kitagawa signals
        month_state_probs = np.array(STATE_PROBS, dtype=float)
        if (year, month) in {(2026, 3), (2026, 4)}:
            month_state_probs[1] += 0.04  # RJ share grows
            month_state_probs[0] -= 0.04  # SP share slightly drops
        month_state_probs = month_state_probs / month_state_probs.sum()

        for _ in range(n_month_orders):
            order_seq += 1
            oid = f"ord_{order_seq:06d}"
            cid = f"cust_{order_seq:06d}"
            c_unique = f"cuniq_{(order_seq % 2800):06d}"

            # 1% missing customer state to exercise UNKNOWN mapping
            if rng.random() < 0.01:
                c_state = None
            else:
                c_state = str(rng.choice(CUSTOMER_STATES, p=month_state_probs))
            c_zip = f"{10000 + int(rng.integers(0, 30)) * 100:05d}"

            customers_rows.append(
                {
                    "customer_id": cid,
                    "customer_unique_id": c_unique,
                    "customer_zip_code_prefix": c_zip,
                    "customer_city": f"city_{(c_state or 'unknown').lower()}",
                    "customer_state": c_state,
                }
            )

            day = int(rng.integers(1, days_in_month + 1))
            hour = int(rng.integers(0, 24))
            minute = int(rng.integers(0, 60))
            second = int(rng.integers(0, 60))
            purchase_ts = datetime(year, month, day, hour, minute, second)

            # Determine items (1% missing items edge case)
            has_items = rng.random() >= 0.01
            n_items = int(rng.choice([1, 2, 3, 4], p=[0.74, 0.17, 0.06, 0.03])) if has_items else 0

            order_goods = 0.0
            order_freight = 0.0
            cat_goods: dict[str, float] = {}
            seller_goods: dict[str, float] = {}
            sellers_seen: set[str] = set()

            base_seller = f"sel_{int(rng.integers(0, n_sellers)):04d}"
            for item_idx in range(1, n_items + 1):
                pid = f"prod_{int(rng.integers(0, n_products)):04d}"
                sid = (
                    base_seller
                    if (item_idx == 1 or rng.random() < 0.7)
                    else f"sel_{int(rng.integers(0, n_sellers)):04d}"
                )
                en_cat = product_en_map[pid]
                base_p = CATEGORY_PRICE_BASE.get(en_cat, 100.0)
                price = round(float(max(12.0, rng.lognormal(np.log(base_p), 0.35))), 2)
                s_state = seller_state_map[sid]
                cross_state = (c_state or "UNKNOWN") != s_state
                freight = round(
                    float(
                        max(
                            8.0,
                            (24.0 if cross_state else 12.0)
                            + 0.04 * price
                            + rng.normal(0, 3.5),
                        )
                    ),
                    2,
                )
                shipping_limit = purchase_ts + timedelta(days=int(rng.integers(2, 6)))
                items_rows.append(
                    {
                        "order_id": oid,
                        "order_item_id": item_idx,
                        "product_id": pid,
                        "seller_id": sid,
                        "shipping_limit_date": shipping_limit.strftime("%Y-%m-%d %H:%M:%S"),
                        "price": price,
                        "freight_value": freight,
                    }
                )
                order_goods = round(order_goods + price, 2)
                order_freight = round(order_freight + freight, 2)
                cat_goods[en_cat] = round(cat_goods.get(en_cat, 0.0) + price, 2)
                seller_goods[sid] = round(seller_goods.get(sid, 0.0) + price, 2)
                sellers_seen.add(sid)

            if cat_goods:
                primary_cat = sorted(cat_goods.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            else:
                primary_cat = "UNKNOWN"
            if seller_goods:
                primary_sid = sorted(seller_goods.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
                primary_s_state = seller_state_map[primary_sid]
            else:
                primary_s_state = "UNKNOWN"

            # Promised days: depends on distance/state + random noise
            eff_c_state = c_state or "UNKNOWN"
            cross_state_flag = 1.0 if (eff_c_state != primary_s_state) else 0.0
            promised_days = int(
                np.clip(
                    round(
                        (16 if cross_state_flag else 9)
                        + rng.normal(0, 4.0)
                    ),
                    4,
                    38,
                )
            )
            est_date = (purchase_ts + timedelta(days=promised_days)).replace(
                hour=0, minute=0, second=0
            )

            # Data-generating process for late probability strictly from purchase-time features
            q4_bump = 0.45 if month in (11, 12) else 0.0
            spring26_bump = 0.35 if (year == 2026 and month == 4 and eff_c_state in {"RJ", "BA"}) else 0.0
            logit = (
                -1.75
                + STATE_DELAY_LOGIT.get(eff_c_state, 0.10)
                + CATEGORY_DELAY_LOGIT.get(primary_cat, 0.0)
                + 0.85 * cross_state_flag
                - 0.14 * (promised_days - 12.0)
                + 0.022 * min(order_freight, 120.0)
                + 0.22 * max(0, n_items - 1)
                + 0.35 * max(0, len(sellers_seen) - 1)
                + (0.18 if purchase_ts.weekday() >= 5 else 0.0)
                + (0.15 if purchase_ts.hour >= 20 else 0.0)
                + q4_bump
                + spring26_bump
            )
            p_late = _sigmoid(logit)

            # Order status & delivery timestamps
            status_roll = rng.random()
            approved_ts = purchase_ts + timedelta(hours=int(rng.integers(1, 36)))
            carrier_ts: datetime | None = purchase_ts + timedelta(days=int(rng.integers(1, 5)))
            delivered_ts: datetime | None = None
            est_ts_out: datetime | None = est_date

            if status_roll < 0.025:
                order_status = "canceled"
                carrier_ts = None
                delivered_ts = None
            elif status_roll < 0.055:
                order_status = "shipped"
                delivered_ts = None
            elif status_roll < 0.062:
                # Edge case: missing estimated delivery date
                order_status = "delivered"
                est_ts_out = None
                delivered_ts = purchase_ts + timedelta(days=int(rng.integers(5, 18)))
            elif status_roll < 0.066:
                # Edge case: timestamp inconsistency (delivered before purchase)
                order_status = "delivered"
                delivered_ts = purchase_ts - timedelta(days=1)
            else:
                order_status = "delivered"
                is_late = rng.random() < p_late
                if is_late:
                    extra_days = int(rng.integers(1, 14))
                    delivered_ts = est_date + timedelta(
                        days=extra_days,
                        hours=int(rng.integers(9, 19)),
                        minutes=int(rng.integers(0, 60)),
                    )
                else:
                    early_days = int(rng.integers(0, max(1, promised_days - 2)))
                    delivered_ts = max(
                        purchase_ts + timedelta(days=2),
                        est_date - timedelta(days=early_days),
                    ) + timedelta(hours=int(rng.integers(8, 18)))

                # Ensure a realistic small right-censored slice near the very end of 2026-04
                if (year, month) == (2026, 4) and day >= 27 and rng.random() < 0.25:
                    delivered_ts = DEMO_AS_OF + timedelta(days=int(rng.integers(2, 10)))

            orders_rows.append(
                {
                    "order_id": oid,
                    "customer_id": cid,
                    "order_status": order_status,
                    "order_purchase_timestamp": purchase_ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "order_approved_at": approved_ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "order_delivered_carrier_date": (
                        carrier_ts.strftime("%Y-%m-%d %H:%M:%S") if carrier_ts else None
                    ),
                    "order_delivered_customer_date": (
                        delivered_ts.strftime("%Y-%m-%d %H:%M:%S") if delivered_ts else None
                    ),
                    "order_estimated_delivery_date": (
                        est_ts_out.strftime("%Y-%m-%d %H:%M:%S") if est_ts_out else None
                    ),
                }
            )

            # Payments (1 to 3 sequential rows)
            total_pay = round(order_goods + order_freight, 2)
            if total_pay > 0:
                n_pays = int(rng.choice([1, 2, 3], p=[0.82, 0.14, 0.04]))
                remaining = total_pay
                for p_seq in range(1, n_pays + 1):
                    if p_seq == n_pays:
                        val = round(remaining, 2)
                    else:
                        val = round(remaining * float(rng.uniform(0.3, 0.65)), 2)
                        remaining = round(remaining - val, 2)
                    p_type = "credit_card" if p_seq == 1 else "voucher"
                    payments_rows.append(
                        {
                            "order_id": oid,
                            "payment_sequential": p_seq,
                            "payment_type": p_type,
                            "payment_installments": int(rng.integers(1, 7))
                            if p_type == "credit_card"
                            else 1,
                            "payment_value": val,
                        }
                    )

            # Reviews (1 or 2 rows for delivered orders)
            if delivered_ts is not None and delivered_ts <= DEMO_AS_OF:
                n_revs = 2 if rng.random() < 0.08 else 1
                late_flag = est_ts_out is not None and delivered_ts.date() > est_ts_out.date()
                for r_idx in range(1, n_revs + 1):
                    score = int(rng.choice([1, 2, 3], p=[0.55, 0.30, 0.15])) if late_flag else int(
                        rng.choice([3, 4, 5], p=[0.10, 0.25, 0.65])
                    )
                    r_create = delivered_ts + timedelta(days=r_idx)
                    r_ans = r_create + timedelta(hours=12)
                    reviews_rows.append(
                        {
                            "review_id": f"rev_{order_seq:06d}_{r_idx}",
                            "order_id": oid,
                            "review_score": score,
                            "review_comment_title": "entrega atrasada" if late_flag else "otimo",
                            "review_comment_message": "demorou mais que o prazo"
                            if late_flag
                            else "chegou no prazo",
                            "review_creation_date": r_create.strftime("%Y-%m-%d %H:%M:%S"),
                            "review_answer_timestamp": r_ans.strftime("%Y-%m-%d %H:%M:%S"),
                        }
                    )

    return {
        "customers": pd.DataFrame(customers_rows),
        "sellers": pd.DataFrame(sellers_rows),
        "orders": pd.DataFrame(orders_rows),
        "order_items": pd.DataFrame(items_rows),
        "order_payments": pd.DataFrame(payments_rows),
        "order_reviews": pd.DataFrame(reviews_rows),
        "products": df_products,
        "category_translation": df_translation,
        "geolocation": df_geolocation,
    }


def write_demo_csvs(output_dir: Path, seed: int = DEMO_SEED) -> dict[str, int]:
    """Write the 9 demo tables as Olist-named CSV files."""
    from commerce_copilot.data.ingest import OLIST_CSV_MAP

    output_dir.mkdir(parents=True, exist_ok=True)
    tables = generate_demo_tables(seed=seed)
    counts: dict[str, int] = {}
    for key, filename in OLIST_CSV_MAP.items():
        df = tables[key]
        df.to_csv(output_dir / filename, index=False)
        counts[key] = int(len(df))
    return counts
