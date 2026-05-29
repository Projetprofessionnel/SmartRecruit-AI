from __future__ import annotations
from datetime import datetime, timezone
import uuid
from typing import Optional, TYPE_CHECKING

from sqlalchemy import String, DateTime, Float, ForeignKey
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship, Mapped, mapped_column

from app.infrastructure.database.models.base import Base

if TYPE_CHECKING:
    from .candidat import Candidat


class Evaluation(Base):
    __tablename__ = "evaluations"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    # ForeignKey links this table to the 'candidats' table.
    # `ondelete="CASCADE"` ensures that if the parent Candidat is deleted, this Evaluation is also deleted.
    candidat_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("candidats.id", ondelete="CASCADE"), nullable=False)
    date_entretien: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    score_pertinence: Mapped[float] = mapped_column(Float, nullable=False)
    score_clarte: Mapped[float] = mapped_column(Float, nullable=False)
    score_coherence: Mapped[float] = mapped_column(Float, nullable=False)
    transcription_complete: Mapped[str] = mapped_column(String, nullable=False)
    commentaires_ia: Mapped[str] = mapped_column(String, nullable=False)

    # Define the relationship to Candidat.
    # `back_populates` links this relationship to the one defined in Candidat.
    candidat: Mapped["Candidat"] = relationship("Candidat", back_populates="evaluations")

    def __repr__(self):
        return f"<Evaluation(id={self.id}, candidat_id={self.candidat_id})>"