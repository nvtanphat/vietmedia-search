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


def _dedupe_legacy_unit_keys(bind: sa.Connection) -> None:
    """Assign unique deterministic unit_key values to legacy segments sharing (version, gen, kind)."""
    segments = sa.table(
        "segments",
        sa.column("id", sa.String),
        sa.column("asset_version_id", sa.String),
        sa.column("generation", sa.String),
        sa.column("kind", sa.String),
        sa.column("start_ms", sa.Integer),
        sa.column("unit_key", sa.String),
    )
    artifacts = sa.table("artifacts", sa.column("segment_id", sa.String))
    ref_ids = {str(r[0]) for r in bind.execute(sa.select(artifacts.c.segment_id).distinct()).fetchall()}
    rows = bind.execute(
        sa.select(
            segments.c.id,
            segments.c.asset_version_id,
            segments.c.generation,
            segments.c.kind,
            segments.c.start_ms,
        )
    ).fetchall()
    groups: dict[tuple[str, str, str], list[tuple[str, int | None]]] = {}
    for seg_id, ver_id, gen, kind, start_ms in rows:
        groups.setdefault((str(ver_id), str(gen), str(kind)), []).append((str(seg_id), start_ms))
    for grp_rows in groups.values():
        if len(grp_rows) <= 1:
            continue
        grp_rows.sort(key=lambda r: (0 if r[0] in ref_ids else 1, 0 if r[1] is None else 1, r[1] or 0, r[0]))
        for idx, (seg_id, start_ms) in enumerate(grp_rows):
            if idx == 0:
                continue
            new_key = f"t_{start_ms}_{seg_id[:8]}" if start_ms is not None else f"legacy_{seg_id[:12]}"
            bind.execute(segments.update().where(segments.c.id == seg_id).values(unit_key=new_key))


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
                sa.ForeignKey("segments.id", ondelete="SET NULL", name="fk_segments_parent_segment_id"),
                nullable=True,
            )
        )
        batch.add_column(sa.Column("bbox_json", sa.JSON(), nullable=True))
        batch.add_column(sa.Column("metadata_json", sa.JSON(), nullable=True))

    _dedupe_legacy_unit_keys(op.get_bind())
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
        batch.drop_constraint("fk_segments_parent_segment_id", type_="foreignkey")
        batch.drop_column("metadata_json")
        batch.drop_column("bbox_json")
        batch.drop_column("parent_segment_id")
        batch.drop_column("unit_key")

    with op.batch_alter_table("assets") as batch:
        batch.drop_constraint("ck_asset_kind", type_="check")
        batch.create_check_constraint("ck_asset_kind", "kind IN ('image', 'video')")
