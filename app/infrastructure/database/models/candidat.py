from __future__ import annotations
from datetime import datetime, timezone
import uuid
from typing import List, Optional, TYPE_CHECKING

from sqlalchemy import String, DateTime
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship, Mapped, mapped_column

from app.infrastructure.database.models.base import Base

if TYPE_CHECKING:
    from .evaluation import Evaluation
    from .shortlist import Shortlist


class Candidat(Base):
    __tablename__ = "candidats"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    nom: Mapped[str] = mapped_column(String, nullable=False)
    email: Mapped[str] = mapped_column(String, nullable=False, unique=True) # Assuming email is unique
    telephone: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    cv_url: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    # Define the relationship to Evaluation.
    # `back_populates` links this relationship to the one defined in Evaluation.
    # `cascade="all, delete-orphan"` ensures that if a Candidat is deleted, their associated Evaluations are also deleted.
    evaluations: Mapped[List["Evaluation"]] = relationship("Evaluation", back_populates="candidat", cascade="all, delete-orphan")

    # Matching shortlists (sourcing + semantic matching)
    # La table correspondante est `shortlists`.
    shortlists: Mapped[List["Shortlist"]] = relationship(
        "Shortlist",
        back_populates="candidat",
        cascade="all, delete-orphan",
    )

    def __repr__(self):
        return f"<Candidat(id={self.id}, email='{self.email}')>"
