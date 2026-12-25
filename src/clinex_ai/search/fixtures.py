"""Controlled test fixture proving Level 0 vs Level 2 online doctor priority flip (Phase 2.5)."""

from __future__ import annotations

from sqlalchemy.orm import Session

from clinex_ai.db.models import Doctor, Specialty


def seed_controlled_triage_fixture(db: Session) -> dict[str, int]:
    """Seed paired high-relevance offline (9/10) and good-relevance online (7/10) doctors.

    Covers all three core neuro-psych specialties plus an irrelevant online doctor to verify
    both the Level 2/3 online priority flip AND the minimum relevance quality floor.
    """
    specs = {
        "neurology": Specialty(
            slug="neurology",
            name_fa="مغز و اعصاب",
            name_en="Neurology",
            category="neuro_psych",
        ),
        "psychiatry": Specialty(
            slug="psychiatry",
            name_fa="روانپزشکی",
            name_en="Psychiatry",
            category="neuro_psych",
        ),
        "psychology": Specialty(
            slug="psychology",
            name_fa="روانشناسی",
            name_en="Psychology",
            category="neuro_psych",
        ),
    }
    db.add_all(specs.values())
    db.flush()

    doctors = [
        # Neurology pair: Offline 9/10 vs Online 7/10
        Doctor(
            external_id="fx-neuro-offline-9",
            source_platform="fixture",
            full_name="دکتر نورولوژی آفلاین برتر",
            specialty_id=specs["neurology"].id,
            bio=(
                "فوق تخصص مغز و اعصاب، درمان میگرن شدید، سردرد، تشنج، ضعف اندام و تاری دید ناگهانی "
                "و اختلالات دوپامینی مغز."
            ),
            rating=4.9,
            review_count=200,
            is_available=True,
            is_online=False,
        ),
        Doctor(
            external_id="fx-neuro-online-7",
            source_platform="fixture",
            full_name="دکتر نورولوژی آنلاین فوری",
            specialty_id=specs["neurology"].id,
            bio="متخصص مغز و اعصاب، ویزیت فوری سردرد، تشنج و ضعف اندام.",
            rating=4.7,
            review_count=80,
            is_available=True,
            is_online=True,
        ),
        # Psychiatry pair: Offline 9/10 vs Online 7/10
        Doctor(
            external_id="fx-psych-offline-9",
            source_platform="fixture",
            full_name="دکتر روانپزشک آفلاین برتر",
            specialty_id=specs["psychiatry"].id,
            bio=(
                "فوق تخصص روانپزشکی، درمان بحران روحی، افکار خودکشی، افسردگی شدید، حملات پانیک، "
                "اضطراب و بیش‌فعالی ADHD و اختلالات دوپامینی."
            ),
            rating=4.9,
            review_count=180,
            is_available=True,
            is_online=False,
        ),
        Doctor(
            external_id="fx-psych-online-7",
            source_platform="fixture",
            full_name="دکتر روانپزشک آنلاین فوری",
            specialty_id=specs["psychiatry"].id,
            bio="متخصص روانپزشکی، مشاوره فوری بحران روحی، حملات پانیک و اضطراب شدید.",
            rating=4.6,
            review_count=60,
            is_available=True,
            is_online=True,
        ),
        # Psychology pair: Offline 9/10 vs Online 7/10
        Doctor(
            external_id="fx-psycho-offline-9",
            source_platform="fixture",
            full_name="روانشناس آفلاین برتر",
            specialty_id=specs["psychology"].id,
            bio=(
                "دکتری روانشناسی بالینی، درمان تخصصی بیش‌فعالی کودک و بزرگسال، عدم تمرکز، "
                "وسواس فکری، اضطراب و بحران‌های هیجانی."
            ),
            rating=4.9,
            review_count=140,
            is_available=True,
            is_online=False,
        ),
        Doctor(
            external_id="fx-psycho-online-7",
            source_platform="fixture",
            full_name="روانشناس آنلاین فوری",
            specialty_id=specs["psychology"].id,
            bio="روانشناس بالینی، مداخله فوری در بحران روحی، اضطراب و عدم تمرکز.",
            rating=4.6,
            review_count=55,
            is_available=True,
            is_online=True,
        ),
        # Quality-floor guard: Online but clinically irrelevant (lumbar disc surgery)
        Doctor(
            external_id="fx-irrelevant-online-2",
            source_platform="fixture",
            full_name="دکتر جراح دیسک کمر آنلاین",
            specialty_id=specs["neurology"].id,
            bio="جراحی دیسک کمر، ستون فقرات، تنگی کانال نخاعی و درد سیاتیک و زانو.",
            rating=5.0,
            review_count=500,
            is_available=True,
            is_online=True,
        ),
    ]
    db.add_all(doctors)
    db.commit()
    return {doc.external_id: doc.id for doc in doctors}
