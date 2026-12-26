"""Add V3 multimodal foundation columns: audio asset kind, segment identity/bbox, artifact spans.

Revision ID: 0003_v3_multimodal_foundation
Revises: 0002_auth_outbox_leases
Create Date: 2026-12-26
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0003_v3_multimodal_foundation"
down_revision = "0002_auth_outbox_leases"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("assets") as batch:
        batch.drop_constraint("ck_asset_kind", type_="check")
        batch.create_check_constraint("ck_asset_kind", "kind IN ('image', 'video', 'audio')")

    with op.batch_alter_table("segments") as batch:
        batch.add_column(sa.Column("unit_key", sa.String(128), nullable=False, server_default="global"))
        batch.add_column(
            sa.Column(
                "parent_segment_id",
                sa.String(36),
                sa.ForeignKey("segments.id", ondelete="SET NULL"),
                nullable=True,
            )
        )
        batch.add_column(sa.Column("bbox_json", sa.JSON(), nullable=True))
        batch.add_column(sa.Column("metadata_json", sa.JSON(), nullable=True))

    op.create_index("ix_segments_parent_segment_id", "segments", ["parent_segment_id"])
    op.create_index(
        "ix_segments_ver_gen_unit",
        "segments",
        ["asset_version_id", "generation", "kind", "unit_key"],
        unique=True,
    )

    with op.batch_alter_table("artifacts") as batch:
        batch.add_column(sa.Column("spans_json", sa.JSON(), nullable=True))
        batch.add_column(sa.Column("metadata_json", sa.JSON(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("artifacts") as batch:
        batch.drop_column("metadata_json")
        batch.drop_column("spans_json")

    op.drop_index("ix_segments_ver_gen_unit", table_name="segments")
    op.drop_index("ix_segments_parent_segment_id", table_name="segments")
    with op.batch_alter_table("segments") as batch:
        batch.drop_column("metadata_json")
        batch.drop_column("bbox_json")
        batch.drop_column("parent_segment_id")
        batch.drop_column("unit_key")

    with op.batch_alter_table("assets") as batch:
        batch.drop_constraint("ck_asset_kind", type_="check")
        batch.create_check_constraint("ck_asset_kind", "kind IN ('image', 'video')")
