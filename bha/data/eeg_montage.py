"""Canonical THINGS-EEG2 channel order and subject-indexed montage metadata.

The upstream THINGS-EEG2 preprocessing code preserves ``info.ch_names`` from
the BrainVision recording in every saved preprocessed dictionary.  The 63
names below were audited against all 20 local train/test files.  The discrete
grid is retained for human-readable audits and plotting.  Attention RoPE uses
the per-subject CapTrak tables published with the NEMAR BIDS release (metres,
RAS axes):

https://github.com/nemarDatasets/nm000232/tree/main

The release contains one ``electrodes.tsv`` per subject/session.  An audit on
2026-08-15 found that all published ``name/x/y/z`` columns are identical; only
the session impedance column differs.  We nevertheless retain an explicit
subject axis and route every batch through its corresponding table.  This
keeps the model interface correct if genuinely subject-digitised coordinates
are supplied later, without misrepresenting impedance as geometry.

Fz is the online reference and is consequently absent from the 63 recorded
channels.  X/Y are centred and expressed in fixed 2-cm units before rotary
encoding, so Q/K dot products depend on relative scalp-plane displacement.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor, nn


THINGS_EEG2_CHANNELS: tuple[str, ...] = (
    "Fp1", "Fp2",
    "AF7", "AF3", "AFz", "AF4", "AF8",
    "F7", "F5", "F3", "F1", "F2", "F4", "F6", "F8",
    "FT9", "FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4",
    "FC6", "FT8", "FT10",
    "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "T8",
    "TP9", "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4",
    "CP6", "TP8", "TP10",
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    "PO7", "PO3", "POz", "PO4", "PO8",
    "O1", "Oz", "O2",
)

THINGS_EEG2_SUBJECTS: tuple[str, ...] = tuple(
    f"sub-{index:02d}" for index in range(1, 11)
)

NEMAR_ELECTRODES_URL_TEMPLATE = (
    "https://raw.githubusercontent.com/nemarDatasets/nm000232/main/"
    "{subject}/ses-{session:02d}/eeg/"
    "{subject}_ses-{session:02d}_space-CapTrak_electrodes.tsv"
)

THINGS_EEG2_POSTERIOR_CHANNELS: tuple[str, ...] = (
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    "PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2",
)

# CapTrak coordinates (metres) from the public THINGS-EEG2 BIDS release,
# reordered into THINGS_EEG2_CHANNELS canonical tensor order.  The upstream
# release repeats this exact XYZ table for all ten subjects and four sessions;
# the per-file impedance column is not a spatial coordinate and is intentionally
# excluded from RoPE.
# These are deliberately frozen in source so training never depends on network
# availability or silently changes with an external metadata revision.
THINGS_EEG2_CAPTRAK_XYZ_METERS: tuple[tuple[float, float, float], ...] = (
    (-0.030902595782959074, 0.1145851808674079, 0.027866574329093563),  # Fp1
    (0.028409487887091203, 0.11534630809630636, 0.027721257722530309),  # Fp2
    (-0.056360665806585115, 0.099151521074956242, 0.025141289515099981),  # AF7
    (-0.035186014918071849, 0.10912956744877292, 0.056439214711789275),  # AF3
    (-0.0012373895244665748, 0.11373993371199299, 0.070383663982707192),  # AFz
    (0.034229850722724775, 0.10981126989940736, 0.057116674323529265),  # AF4
    (0.054225454544243087, 0.099831616804397158, 0.02491507170177891),  # AF8
    (-0.071876632509706162, 0.073103532172759583, 0.025790455878917741),  # F7
    (-0.066054090920549438, 0.080239783575811421, 0.053771079274632802),  # F5
    (-0.051809045862370763, 0.086687902319172394, 0.078714093028838292),  # F3
    (-0.029043954610346055, 0.091448479199122634, 0.096618650294424874),  # F1
    (0.027967905749604307, 0.091869963967437851, 0.095779918375317186),  # F2
    (0.050274270281095212, 0.087438385860064999, 0.077270654342346368),  # F4
    (0.066331334238161899, 0.081528962697426793, 0.053116279380060916),  # F6
    (0.071435261800975647, 0.074505121848278261, 0.025101027393181548),  # F8
    (-0.085796549075763298, 0.043081710371729039, -0.01157567583844054),  # FT9
    (-0.082489318340553994, 0.044848743500854452, 0.027680584654195248),  # FT7
    (-0.078905983805926588, 0.051367389393278916, 0.062962347939223437),  # FC5
    (-0.061852344531741113, 0.057133289447271314, 0.093765828829526027),  # FC3
    (-0.035715867829371882, 0.06171406221864098, 0.11798301537735789),  # FC1
    (-0.0012714337533993952, 0.063459792253533431, 0.12657198384237547),  # FCz
    (0.03313097492028421, 0.061828483935138262, 0.11678169813445863),  # FC2
    (0.060625474352247244, 0.05770741653090674, 0.093794618044884454),  # FC4
    (0.077846611836114077, 0.05209880614588322, 0.062867106289256999),  # FC6
    (0.080104319650050826, 0.045553577040141964, 0.027412390613802098),  # FT8
    (0.082390646657718905, 0.042274909599201341, -0.011673128497876314),  # FT10
    (-0.085982085408590814, 0.014871643830998479, 0.031173373739049132),  # T7
    (-0.082085306181790857, 0.019293632972432445, 0.069489667728191207),  # C5
    (-0.06714873038365092, 0.023358234962598565, 0.10451068106025274),  # C3
    (-0.037937831285299435, 0.026337454328592032, 0.12977060888830635),  # C1
    (-0.0013741408533525957, 0.027617093717945417, 0.1401994941744),  # Cz
    (0.035892709469692044, 0.026358135962367156, 0.12841234097161527),  # C2
    (0.065328873267851889, 0.02357310071942504, 0.10369243420048097),  # C4
    (0.08165316193008805, 0.019695654106231551, 0.069481807105570767),  # C6
    (0.08326136240706139, 0.015258183861365685, 0.030972968524064372),  # T8
    (-0.087555840812049437, -0.017629016355695481, -0.0034024089114834954),  # TP9
    (-0.086757285361941522, -0.014950971454822267, 0.035158656159102353),  # TP7
    (-0.081513518559170495, -0.013345688457798027, 0.073132627123677477),  # CP5
    (-0.065472240971492249, -0.011896599111525148, 0.10777792004227077),  # CP3
    (-0.037425132868026553, -0.010824235244308918, 0.13344371157184573),  # CP1
    (-0.0015249123600369623, -0.010518376261361682, 0.14154914397630131),  # CPz
    (0.0364719521247076, -0.010903793865136614, 0.13281227263122153),  # CP2
    (0.064696247601267104, -0.011991179362648905, 0.10771287092399104),  # CP4
    (0.081401100273601354, -0.01346204793715924, 0.073363670038617351),  # CP6
    (0.083622315328942251, -0.01508567532515739, 0.035057696834790389),  # TP8
    (0.084222192022413128, -0.018769085061997915, -0.0035347715279526182),  # TP10
    (-0.074457971974012035, -0.0421231600703902, 0.041273631387385656),  # P7
    (-0.069299847783044072, -0.043226969304827736, 0.07225380245654861),  # P5
    (-0.055038239253150427, -0.044210301045244788, 0.099908976922013171),  # P3
    (-0.030653624162682504, -0.04492738508964679, 0.11947204537971742),  # P1
    (-0.0017094524972804195, -0.045212993196293919, 0.12667292418210063),  # Pz
    (0.029886386222411618, -0.045032544049406181, 0.12074781507025559),  # P2
    (0.053636008012841616, -0.044334525348021875, 0.10051602773215543),  # P4
    (0.06586061191164945, -0.043338519693115501, 0.07194130862688547),  # P6
    (0.071032463438488652, -0.042259980642722669, 0.041198862781955337),  # P8
    (-0.056948628595126505, -0.065923242683492311, 0.047907438021995638),  # PO7
    (-0.038624608976388995, -0.067361580531627122, 0.082415552652086776),  # PO3
    (-0.0018998318804281135, -0.068054099030941437, 0.095909999361247805),  # POz
    (0.034667785871749013, -0.067662138237776878, 0.081646529391329714),  # PO4
    (0.053557315442322492, -0.066416940378264705, 0.047850975850471308),  # PO8
    (-0.031573565325189602, -0.080568350053181109, 0.054789645624052044),  # O1
    (-0.0020602535535243641, -0.082782990359196146, 0.060736630607740177),  # Oz
    (0.027683093109090593, -0.080488841612757364, 0.054734081477798541),  # O2
)

THINGS_EEG2_ROPE_METERS_PER_UNIT = 0.02

# Nine anterior-to-posterior rows and eleven left-to-right columns.  Empty
# cells are anatomical gaps rather than missing data.
THINGS_EEG2_MONTAGE_GRID: tuple[tuple[str | None, ...], ...] = (
    (None, None, None, None, "Fp1", None, "Fp2", None, None, None, None),
    (None, "AF7", None, "AF3", None, "AFz", None, "AF4", None, "AF8", None),
    (None, "F7", "F5", "F3", "F1", None, "F2", "F4", "F6", "F8", None),
    ("FT9", "FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "FT8", "FT10"),
    (None, "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "T8", None),
    ("TP9", "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "TP8", "TP10"),
    (None, "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8", None),
    (None, "PO7", None, "PO3", None, "POz", None, "PO4", None, "PO8", None),
    (None, None, None, None, "O1", "Oz", "O2", None, None, None, None),
)


def _build_grid_xy() -> Tensor:
    positions: dict[str, tuple[float, float]] = {}
    center_y = (len(THINGS_EEG2_MONTAGE_GRID) - 1) / 2.0
    center_x = (len(THINGS_EEG2_MONTAGE_GRID[0]) - 1) / 2.0
    for row, cells in enumerate(THINGS_EEG2_MONTAGE_GRID):
        if len(cells) != len(THINGS_EEG2_MONTAGE_GRID[0]):
            raise RuntimeError("THINGS-EEG2 montage rows must have equal width")
        for column, name in enumerate(cells):
            if name is None:
                continue
            if name in positions:
                raise RuntimeError(f"Duplicate montage electrode {name}")
            positions[name] = (column - center_x, row - center_y)
    if set(positions) != set(THINGS_EEG2_CHANNELS):
        missing = sorted(set(THINGS_EEG2_CHANNELS) - set(positions))
        extra = sorted(set(positions) - set(THINGS_EEG2_CHANNELS))
        raise RuntimeError(
            f"Montage/channel mismatch: missing={missing}, extra={extra}"
        )
    if len(THINGS_EEG2_CHANNELS) != 63 or len(set(THINGS_EEG2_CHANNELS)) != 63:
        raise RuntimeError("Canonical THINGS-EEG2 channel list must contain 63 unique names")
    if THINGS_EEG2_CHANNELS[46:63] != THINGS_EEG2_POSTERIOR_CHANNELS:
        raise RuntimeError("Canonical IDs 46:63 are not the required posterior subset")
    return torch.tensor(
        [positions[name] for name in THINGS_EEG2_CHANNELS], dtype=torch.float32
    )


THINGS_EEG2_GRID_XY = _build_grid_xy()


def _build_captrak_xy(
    xyz_metres: Sequence[Sequence[float]] = THINGS_EEG2_CAPTRAK_XYZ_METERS,
) -> Tensor:
    if len(xyz_metres) != len(THINGS_EEG2_CHANNELS):
        raise RuntimeError("CapTrak coordinate table must contain 63 rows")
    xyz = torch.tensor(xyz_metres, dtype=torch.float32)
    if not torch.isfinite(xyz).all():
        raise RuntimeError("CapTrak coordinate table contains non-finite values")
    xy = xyz[:, :2]
    xy = xy - xy.mean(dim=0, keepdim=True)
    return xy / THINGS_EEG2_ROPE_METERS_PER_UNIT


# The subject-indexed table is the source of truth used by montage RoPE.  NEMAR
# currently publishes identical XYZ values for all subjects, so the rows are
# equal by source rather than by an implementation fallback.
THINGS_EEG2_SUBJECT_CAPTRAK_XYZ_METERS: tuple[
    tuple[tuple[float, float, float], ...], ...
] = tuple(THINGS_EEG2_CAPTRAK_XYZ_METERS for _ in THINGS_EEG2_SUBJECTS)

THINGS_EEG2_SUBJECT_MONTAGE_XY = torch.stack(
    [_build_captrak_xy(xyz) for xyz in THINGS_EEG2_SUBJECT_CAPTRAK_XYZ_METERS]
)

# Backward-compatible public name for code that intentionally wants the common
# public template.  New BrainViT paths use THINGS_EEG2_SUBJECT_MONTAGE_XY.
THINGS_EEG2_MONTAGE_XY = _build_captrak_xy()


def nemar_electrodes_url(subject: str, session: int = 1) -> str:
    """Return the authoritative NEMAR electrodes.tsv URL for an audit."""

    subject = str(subject)
    if subject not in THINGS_EEG2_SUBJECTS:
        raise ValueError(
            f"Unknown THINGS-EEG2 subject {subject!r}; "
            f"expected one of {THINGS_EEG2_SUBJECTS}"
        )
    if not 1 <= int(session) <= 4:
        raise ValueError(f"THINGS-EEG2 session must be in 1..4, got {session}")
    return NEMAR_ELECTRODES_URL_TEMPLATE.format(
        subject=subject, session=int(session)
    )


def read_preprocessed_channel_names(path: str | Path) -> tuple[str, ...]:
    """Read ``ch_names`` from the tail of a THINGS-EEG2 ``np.save`` dict.

    Loading these files normally materializes several gigabytes of EEG before
    exposing the small metadata list.  The saved dictionaries use pickle
    protocol 4 and place ``ch_names`` after the large EEG array, so this strict
    metadata reader parses only the final MiB.  An unfamiliar encoding fails
    closed instead of silently bypassing the montage gate.
    """

    path = Path(path)
    tail_bytes = min(path.stat().st_size, 1 << 20)
    with path.open("rb") as handle:
        handle.seek(-tail_bytes, 2)
        payload = handle.read(tail_bytes)
    marker = b"\x8c\x08ch_names\x94\x5d\x94\x28"
    offset = payload.rfind(marker)
    if offset < 0:
        raise RuntimeError(f"Cannot locate protocol-4 ch_names metadata in {path}")
    cursor = offset + len(marker)
    names: list[str] = []
    while cursor < len(payload):
        opcode = payload[cursor]
        if opcode == 0x65:  # APPENDS: end of the channel-name list
            break
        if opcode != 0x8C:  # SHORT_BINUNICODE
            raise RuntimeError(
                f"Unexpected ch_names pickle opcode 0x{opcode:02x} in {path}"
            )
        length = payload[cursor + 1]
        start = cursor + 2
        stop = start + length
        names.append(payload[start:stop].decode("utf-8"))
        cursor = stop
        if cursor < len(payload) and payload[cursor] == 0x94:  # MEMOIZE
            cursor += 1
    if cursor >= len(payload) or payload[cursor] != 0x65:
        raise RuntimeError(f"Unterminated ch_names metadata in {path}")
    return tuple(names)


def assert_things_eeg2_dataset_files(
    data_root: str | Path,
    subjects: Sequence[str],
    *,
    splits: Sequence[str] = ("training", "test"),
) -> None:
    """Audit every requested subject/split before allocating the EEG arrays."""

    root = Path(data_root)
    for subject in subjects:
        for split in splits:
            path = root / str(subject) / f"preprocessed_eeg_{split}.npy"
            if not path.is_file():
                raise FileNotFoundError(path)
            assert_things_eeg2_channel_order(
                read_preprocessed_channel_names(path), context=str(path)
            )


def assert_things_eeg2_channel_order(
    channel_names: Sequence[str], *, context: str = "THINGS-EEG2 input"
) -> None:
    """Fail closed when a dataset does not use the audited canonical order."""

    actual = tuple(str(name) for name in channel_names)
    if actual != THINGS_EEG2_CHANNELS:
        mismatch = next(
            (
                index,
                THINGS_EEG2_CHANNELS[index] if index < 63 else "<end>",
                actual[index] if index < len(actual) else "<end>",
            )
            for index in range(max(63, len(actual)))
            if index >= 63
            or index >= len(actual)
            or actual[index] != THINGS_EEG2_CHANNELS[index]
        )
        raise RuntimeError(
            f"{context}: canonical 63-channel gate failed at index "
            f"{mismatch[0]} (expected {mismatch[1]!r}, got {mismatch[2]!r}); "
            "montage RoPE training/evaluation is blocked"
        )
    posterior = actual[46:63]
    if posterior != THINGS_EEG2_POSTERIOR_CHANNELS:
        raise RuntimeError(
            f"{context}: IDs 46:63 are {posterior}, expected "
            f"{THINGS_EEG2_POSTERIOR_CHANNELS}"
        )


class MontageRoPE2D(nn.Module):
    """Apply independent x/y rotary phases to query/key pairs.

    ``xy`` may be shared across a batch as ``[L, 2]`` or selected per sample
    as ``[B, L, 2]``.
    """

    def __init__(self, head_dim: int, base: float = 10_000.0) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        # Each axis needs pairs.  Use the largest equal x/y allocation that
        # fits; for BrainViT D=250,H=4 this rotates 30+30 of 62 dimensions.
        self.axis_dim = (self.head_dim // 4) * 2
        if self.axis_dim < 2:
            raise ValueError(f"head_dim={head_dim} is too small for 2-D RoPE")
        pair_count = self.axis_dim // 2
        inv_freq = float(base) ** (
            -torch.arange(pair_count, dtype=torch.float32) / pair_count
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _rotate_axis(self, values: Tensor, positions: Tensor) -> Tensor:
        angles = positions.to(device=values.device, dtype=torch.float32)
        if angles.ndim == 1:
            angles = angles[None, :, None] * self.inv_freq[None, None, :]
        elif angles.ndim == 2:
            angles = angles[:, :, None] * self.inv_freq[None, None, :]
        else:
            raise ValueError(
                "RoPE axis positions must be [L] or [B,L], got "
                f"{tuple(angles.shape)}"
            )
        cosine = angles.cos()[:, :, None, :].to(dtype=values.dtype)
        sine = angles.sin()[:, :, None, :].to(dtype=values.dtype)
        even = values[..., 0::2]
        odd = values[..., 1::2]
        rotated = torch.stack(
            (even * cosine - odd * sine, even * sine + odd * cosine), dim=-1
        )
        return rotated.flatten(start_dim=-2)

    def _apply_rotary(self, values: Tensor, xy: Tensor) -> Tensor:
        if values.ndim != 4 or values.shape[-1] != self.head_dim:
            raise ValueError(
                f"2-D RoPE expects [B,L,H,{self.head_dim}], got {tuple(values.shape)}"
            )
        valid_shared = xy.ndim == 2 and xy.shape == (values.shape[1], 2)
        valid_batched = (
            xy.ndim == 3
            and xy.shape == (values.shape[0], values.shape[1], 2)
        )
        if not (valid_shared or valid_batched):
            raise ValueError(
                "2-D RoPE expects positions "
                f"[{values.shape[1]},2] or "
                f"[{values.shape[0]},{values.shape[1]},2], got "
                f"{tuple(xy.shape)}"
            )
        x_end = self.axis_dim
        y_end = 2 * self.axis_dim
        x_positions = xy[:, 0] if xy.ndim == 2 else xy[..., 0]
        y_positions = xy[:, 1] if xy.ndim == 2 else xy[..., 1]
        x_rotated = self._rotate_axis(values[..., :x_end], x_positions)
        y_rotated = self._rotate_axis(
            values[..., x_end:y_end], y_positions
        )
        return torch.cat((x_rotated, y_rotated, values[..., y_end:]), dim=-1)

    def forward(self, queries: Tensor, keys: Tensor, xy: Tensor) -> tuple[Tensor, Tensor]:
        if queries.shape[1] != keys.shape[1]:
            raise ValueError("MontageRoPE2D is defined for channel self-attention")
        return self._apply_rotary(queries, xy), self._apply_rotary(keys, xy)


class MontageRoPE3D(nn.Module):
    """Independent ``(x, y, t)`` rotary phases for EEG patch tokens.

    Positions may be shared as ``[L, 3]`` or selected per sample as
    ``[B, L, 3]``.  Each axis receives the largest equal even slice that fits
    the attention head; any remaining dimensions pass through unchanged.
    """

    def __init__(self, head_dim: int, base: float = 10_000.0) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.axis_dim = (self.head_dim // 6) * 2
        if self.axis_dim < 2:
            raise ValueError(f"head_dim={head_dim} is too small for 3-D RoPE")
        pair_count = self.axis_dim // 2
        inv_freq = float(base) ** (
            -torch.arange(pair_count, dtype=torch.float32) / pair_count
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _rotate_axis(self, values: Tensor, positions: Tensor) -> Tensor:
        angles = positions.to(device=values.device, dtype=torch.float32)
        if angles.ndim == 1:
            angles = angles[None, :, None] * self.inv_freq[None, None, :]
        elif angles.ndim == 2:
            angles = angles[:, :, None] * self.inv_freq[None, None, :]
        else:
            raise ValueError(
                "RoPE axis positions must be [L] or [B,L], got "
                f"{tuple(angles.shape)}"
            )
        cosine = angles.cos()[:, :, None, :].to(dtype=values.dtype)
        sine = angles.sin()[:, :, None, :].to(dtype=values.dtype)
        even = values[..., 0::2]
        odd = values[..., 1::2]
        rotated = torch.stack(
            (even * cosine - odd * sine, even * sine + odd * cosine), dim=-1
        )
        return rotated.flatten(start_dim=-2)

    def _apply_rotary(self, values: Tensor, xyt: Tensor) -> Tensor:
        if values.ndim != 4 or values.shape[-1] != self.head_dim:
            raise ValueError(
                f"3-D RoPE expects [B,L,H,{self.head_dim}], got "
                f"{tuple(values.shape)}"
            )
        valid_shared = xyt.ndim == 2 and xyt.shape == (values.shape[1], 3)
        valid_batched = (
            xyt.ndim == 3
            and xyt.shape == (values.shape[0], values.shape[1], 3)
        )
        if not (valid_shared or valid_batched):
            raise ValueError(
                "3-D RoPE expects positions "
                f"[{values.shape[1]},3] or "
                f"[{values.shape[0]},{values.shape[1]},3], got "
                f"{tuple(xyt.shape)}"
            )

        rotated_axes: list[Tensor] = []
        for axis in range(3):
            start = axis * self.axis_dim
            stop = start + self.axis_dim
            axis_positions = (
                xyt[:, axis] if xyt.ndim == 2 else xyt[..., axis]
            )
            rotated_axes.append(
                self._rotate_axis(values[..., start:stop], axis_positions)
            )
        remainder_start = 3 * self.axis_dim
        return torch.cat(
            (*rotated_axes, values[..., remainder_start:]), dim=-1
        )

    def forward(
        self, queries: Tensor, keys: Tensor, xyt: Tensor
    ) -> tuple[Tensor, Tensor]:
        if queries.shape[1] != keys.shape[1]:
            raise ValueError(
                "MontageRoPE3D is defined for self-attention sequences"
            )
        return self._apply_rotary(queries, xyt), self._apply_rotary(keys, xyt)


__all__ = [
    "MontageRoPE2D",
    "MontageRoPE3D",
    "NEMAR_ELECTRODES_URL_TEMPLATE",
    "THINGS_EEG2_CAPTRAK_XYZ_METERS",
    "THINGS_EEG2_CHANNELS",
    "THINGS_EEG2_GRID_XY",
    "THINGS_EEG2_MONTAGE_GRID",
    "THINGS_EEG2_MONTAGE_XY",
    "THINGS_EEG2_POSTERIOR_CHANNELS",
    "THINGS_EEG2_ROPE_METERS_PER_UNIT",
    "THINGS_EEG2_SUBJECTS",
    "THINGS_EEG2_SUBJECT_CAPTRAK_XYZ_METERS",
    "THINGS_EEG2_SUBJECT_MONTAGE_XY",
    "assert_things_eeg2_dataset_files",
    "assert_things_eeg2_channel_order",
    "nemar_electrodes_url",
    "read_preprocessed_channel_names",
]
