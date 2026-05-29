from __future__ import annotations

from datetime import datetime, timezone
import uuid

from sqlalchemy import String, DateTime, Float, ForeignKey
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.infrastructure.database.models.base import Base

# NOTE:
# - correspond à la table shortlists définie dans app/postgres/init/init.sql
# - on garde les champs nullable/optionnels côté modèle pour rester permissif.


class Shortlist(Base):
    __tablename__ = "shortlists"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    jd_key: Mapped[str] = mapped_column(String, nullable=False, index=True)

    candidat_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("candidats.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    score_cosinus: Mapped[float] = mapped_column(Float, nullable=False)

    nom_candidat: Mapped[str | None] = mapped_column(String, nullable=True)
    email_candidat: Mapped[str | None] = mapped_column(String, nullable=True)
    cv_url: Mapped[str | None] = mapped_column(String, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    # relation optionnelle
    candidat = relationship("Candidat", back_populates="shortlists")
