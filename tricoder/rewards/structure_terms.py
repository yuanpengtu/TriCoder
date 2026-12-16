"""Structure terms for the 2D rewards: what a program drew,
not how its image looks.

Capture runs inside the sandbox render worker (Python 3.9; matplotlib, RDKit and
Indigo are imported lazily, only by the capture a route installs); scoring runs
on the trainer from the captured JSON. Functions are deterministic, change no
state outside their own context manager, return None on odd input and never
raise. No score is a benchmark's formula (the 10/24 UniSVG rule): ChemDraw uses
canonical-SMILES identity and an MCS atom share (not Morgan Tanimoto),
ChartMimic per-kind value quantiles and word Dice (not its traced F1s),
Design2Code word recall of visible text (not its block matching).
"""

from __future__ import annotations

import collections
import contextlib
import importlib
import math
import re
import time
from html.parser import HTMLParser

MAX_MOLECULES = 16
MAX_SMILES = 1000
MCS_SECONDS = 2
MAX_SERIES = 24
MAX_POINTS = 32
MAX_TEXTS = 100
MAX_TEXT = 80
MAX_FIGURES = 4
MAX_PAGE_TEXT = 20000

# Draw entry points a ChemDraw program may call: (module, class or None,
# attribute names). Draw.MolToImage reaches MolDraw2D.DrawMolecule in Python,
# but PrepareAndDrawMolecule and the grid draws reach it only in C++, so the
# module functions are wrapped too; duplicates are removed by SMILES.
DRAW_ENTRY_POINTS = (
    (
        "rdkit.Chem.Draw.rdMolDraw2D",
        "MolDraw2D",
        ("DrawMolecule", "DrawMolecules", "DrawMoleculeWithHighlights"),
    ),
    ("rdkit.Chem.Draw.rdMolDraw2D", None, ("PrepareAndDrawMolecule",)),
    (
        "rdkit.Chem.Draw",
        None,
        ("MolToImage", "MolToFile", "MolsToGridImage", "MolsToImage"),
    ),
    (
        "indigo.renderer",
        "IndigoRenderer",
        (
            "renderToBuffer",
            "renderToString",
            "renderToFile",
            "renderGridToFile",
            "renderGridToBuffer",
        ),
    ),
)


def canonical_smiles(mol):
    """RDKit canonical SMILES of a molecule without explicit hydrogens or atom
    maps (drawing choices, not a different molecule); None if odd."""
    try:
        from rdkit import Chem

        mol = Chem.Mol(mol)
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        try:
            mol = Chem.RemoveHs(mol)
        except Exception:
            pass
        smiles = Chem.MolToSmiles(mol)
        return smiles if 0 < len(smiles) <= MAX_SMILES else None
    except Exception:
        return None


def _drawn_molecules(value):
    """RDKit molecules in one call argument: a Mol, a list or tuple of them,
    an Indigo molecule, or an Indigo array (converted through its SMILES)."""
    kind = type(value).__name__
    if kind in ("Mol", "RWMol"):
        return [value]
    if isinstance(value, (list, tuple)):
        return [
            x for x in value[:MAX_MOLECULES] if type(x).__name__ in ("Mol", "RWMol")
        ]
    if kind != "IndigoObject":
        return []
    from rdkit import Chem

    try:
        items = [value.smiles()]
    except Exception:  # not a molecule: an Indigo array of them
        items = [item.smiles() for item in value.iterateArray()][:MAX_MOLECULES]
    return [m for m in map(Chem.MolFromSmiles, items) if m is not None]


@contextlib.contextmanager
def capture_molecules():
    """Record the molecules a program draws with RDKit or Indigo, as unique
    canonical SMILES in drawing order (at most MAX_MOLECULES), in the yielded
    list. Install only for chemistry programs: it imports RDKit and Indigo.
    A molecule counts once its draw call returned."""
    drawn, patched = [], []

    def record(args, kwargs):
        try:
            for value in (*args, *kwargs.values()):
                for mol in _drawn_molecules(value):
                    smiles = canonical_smiles(mol)
                    if smiles and smiles not in drawn and len(drawn) < MAX_MOLECULES:
                        drawn.append(smiles)
        except Exception:
            pass

    def wrap(original):
        def wrapper(*args, **kwargs):
            result = original(*args, **kwargs)
            record(args, kwargs)
            return result

        return wrapper

    for module_name, owner_name, names in DRAW_ENTRY_POINTS:
        try:
            module = importlib.import_module(module_name)
            owner = getattr(module, owner_name) if owner_name else module
        except Exception:
            continue
        for name in names:
            original = getattr(owner, name, None)
            if callable(original):
                try:
                    setattr(owner, name, wrap(original))
                    patched.append((owner, name, original))
                except Exception:
                    pass
    try:
        yield drawn
    finally:
        for owner, name, original in reversed(patched):
            setattr(owner, name, original)


def molecule_scores(gen_smiles, ref_smiles):
    """{"exact": 0 or 1, "mcs_ratio": float in [0, 1]} of the best drawn
    molecule against the reference: canonical-SMILES identity, else the
    largest maximum-common-substructure atom count over the larger molecule's
    atoms (rings match only rings, and only whole). All MCS searches share an
    MCS_SECONDS budget, so a slow host can lower a ratio. Nothing drawn scores
    0; None if the reference does not parse or RDKit is missing."""
    try:
        from rdkit import Chem
        from rdkit.Chem import rdFMCS

        ref = Chem.MolFromSmiles(ref_smiles) if isinstance(ref_smiles, str) else None
        canonical = canonical_smiles(ref) if ref is not None else None
        if canonical is None:
            return None
        ref = Chem.MolFromSmiles(canonical)
        best = 0.0
        deadline = time.monotonic() + MCS_SECONDS
        for smiles in list(gen_smiles or [])[:MAX_MOLECULES]:
            mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
            if mol is None:
                continue
            if canonical_smiles(mol) == canonical:
                return {"exact": 1, "mcs_ratio": 1.0}
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            mcs = rdFMCS.FindMCS(
                [mol, ref],
                timeout=max(1, math.ceil(remaining)),
                ringMatchesRingOnly=True,
                completeRingsOnly=True,
            )
            atoms = max(mol.GetNumAtoms(), ref.GetNumAtoms())
            best = max(best, mcs.numAtoms / atoms if atoms else 0.0)
        return {"exact": 0, "mcs_ratio": round(best, 4)}
    except Exception:
        return None


def _number(value):
    """value to 4 significant digits; None if not a finite number."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return float(f"{value:.4g}") if math.isfinite(value) else None


def _sample(values):
    """Finite values, thinned evenly by position to at most MAX_POINTS."""
    values = [v for v in map(_number, values) if v is not None]
    if len(values) > MAX_POINTS:
        step = (len(values) - 1) / (MAX_POINTS - 1)
        values = [values[round(i * step)] for i in range(MAX_POINTS)]
    return values


def _is_number(text):
    """An automatic numeric tick label (mathtext powers included)."""
    text = re.sub(r"\\mathdefault|[${}^\\%,\s]", "", text).replace("−", "-")
    try:
        float(text)
        return True
    except ValueError:
        return False


def figure_data(fig):
    """Data and texts a matplotlib figure shows, read from its artists. Call
    it after the figure was drawn (capture_figures does), when tick labels
    exist. {"series": {kind: [[values]]}, "texts": [str]}: kinds are line
    (y values), bar (bar values), scatter (x values, then y values), pie
    (wedge shares) and grid (image or mesh cells); at most MAX_SERIES series
    of MAX_POINTS values at 4 significant digits. Texts are titles, axis
    labels, non-numeric tick labels, legend entries and annotations, at most
    MAX_TEXTS of MAX_TEXT characters. None if odd."""
    try:
        from matplotlib.collections import PathCollection, QuadMesh
        from matplotlib.container import BarContainer
        from matplotlib.patches import Wedge

        series, texts = collections.defaultdict(list), []

        def add(kind, read, artist):
            # One odd artist (no array, masked cells) costs only its own series.
            try:
                values = _sample(read(artist))
            except Exception:
                return
            if values and sum(map(len, series.values())) < MAX_SERIES:
                series[kind].append(values)

        def cells(array):
            return array.compressed() if hasattr(array, "compressed") else array.ravel()

        def bars(container):
            values = getattr(container, "datavalues", None)  # matplotlib >= 3.4
            if values is None:
                values = [patch.get_height() for patch in container.patches]
            return values

        def say(text, ticks=False):
            text = " ".join(str(text).split())[:MAX_TEXT]
            if text and len(texts) < MAX_TEXTS and not (ticks and _is_number(text)):
                texts.append(text)

        def legend_texts(legend):
            for text in legend.get_texts() if legend is not None else []:
                say(text.get_text())

        for text in fig.texts:
            say(text.get_text())
        for legend in fig.legends:
            legend_texts(legend)
        for ax in fig.axes:
            for loc in ("left", "center", "right"):
                say(ax.get_title(loc=loc))
            say(ax.get_xlabel())
            say(ax.get_ylabel())
            if hasattr(ax, "get_zlabel"):
                say(ax.get_zlabel())
            for label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
                say(label.get_text(), ticks=True)
            legend_texts(ax.get_legend())
            for text in ax.texts:
                say(text.get_text())
            for line in ax.get_lines():
                add("line", lambda a: a.get_xydata()[:, 1], line)
            for container in ax.containers:
                if isinstance(container, BarContainer):
                    add("bar", bars, container)
            wedges = [patch for patch in ax.patches if isinstance(patch, Wedge)]
            if wedges:
                add("pie", lambda ws: [(w.theta2 - w.theta1) / 360 for w in ws], wedges)
            for collection in ax.collections:
                if isinstance(collection, PathCollection):
                    add("scatter", lambda c: cells(c.get_offsets()[:, 0]), collection)
                    add("scatter", lambda c: cells(c.get_offsets()[:, 1]), collection)
                elif isinstance(collection, QuadMesh):
                    add("grid", lambda c: cells(c.get_array()), collection)
            for image in ax.get_images():
                add("grid", lambda i: cells(i.get_array()), image)
        return {"series": dict(series), "texts": texts}
    except Exception:
        return None


@contextlib.contextmanager
def capture_figures():
    """figure_data of each figure the program saves (at most MAX_FIGURES),
    taken right after Figure.savefig returns: the figure is drawn then, and a
    later plt.close cannot lose it. Install only for matplotlib programs: it
    imports matplotlib."""
    captured = []
    try:
        from matplotlib.figure import Figure

        original = Figure.savefig
    except Exception:
        yield captured
        return

    def savefig(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        if len(captured) < MAX_FIGURES:
            data = figure_data(self)
            if data is not None:
                captured.append(data)
        return result

    Figure.savefig = savefig
    try:
        yield captured
    finally:
        Figure.savefig = original


def _words(text):
    return re.findall(r"\w+", text.lower())


def _quantiles(values):
    """MAX_POINTS nearest-rank quantiles of a non-empty list."""
    values = sorted(values)
    last = len(values) - 1
    return [values[round(i * last / (MAX_POINTS - 1))] for i in range(MAX_POINTS)]


def chart_scores(gen, ref):
    """{"data", "text"}, each in [0, 1] or None, symmetric in gen and ref.
    data: for every series kind either figure has (0 if only one has it), the
    pooled values' quantiles compared as 1 - mean |a - b| / range of both;
    the mean over kinds. It ignores order, so it scores values, not layout.
    text: Dice overlap of the two word multisets. A field both figures lack
    is None; None if an input is not a figure_data result."""
    try:
        sides = []
        for data in (gen, ref):
            pooled = {}
            for kind, rows in data["series"].items():
                values = [float(v) for row in rows for v in row]
                if values:
                    pooled[kind] = values
            sides.append((pooled, collections.Counter(_words(" ".join(data["texts"])))))
        (gen_series, gen_words), (ref_series, ref_words) = sides
        scores = []
        for kind in sorted(set(gen_series) | set(ref_series)):
            if kind not in gen_series or kind not in ref_series:
                scores.append(0.0)
                continue
            a, b = _quantiles(gen_series[kind]), _quantiles(ref_series[kind])
            scale = max(a + b) - min(a + b)
            error = sum(abs(x - y) for x, y in zip(a, b)) / MAX_POINTS
            scores.append(1.0 - error / scale if scale > 0 else 1.0)
        total = sum(gen_words.values()) + sum(ref_words.values())
        return {
            "data": round(sum(scores) / len(scores), 4) if scores else None,
            "text": (
                round(2 * sum((gen_words & ref_words).values()) / total, 4)
                if total
                else None
            ),
        }
    except Exception:
        return None


class _VisibleText(HTMLParser):
    SKIP = {"head", "script", "style", "noscript", "template", "title"}
    VOID = {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
    HIDDEN = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden", re.I)

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.open, self.parts = [], []

    def handle_starttag(self, tag, attrs):
        if tag not in self.VOID:
            attrs = dict(attrs)
            hidden = (
                tag in self.SKIP
                or "hidden" in attrs
                or bool(self.HIDDEN.search(attrs.get("style") or ""))
            )
            self.open.append((tag, hidden))

    def handle_startendtag(self, tag, attrs):
        pass  # <x/> holds no text

    def handle_endtag(self, tag):
        # Close up to the matching tag: unclosed <p>/<li> inside it end too.
        for index in range(len(self.open) - 1, -1, -1):
            if self.open[index][0] == tag:
                del self.open[index:]
                return

    def handle_data(self, data):
        if not any(hidden for _, hidden in self.open):
            self.parts.append(data)


def visible_text(html):
    """Text a page shows, from a static parse: head, script, style and
    hidden elements (hidden attribute, display:none, visibility:hidden)
    dropped, whitespace collapsed, at most MAX_PAGE_TEXT characters. Text a
    script would write is not seen. None if odd."""
    try:
        parser = _VisibleText()
        parser.feed(html)
        parser.close()
        return " ".join(" ".join(parser.parts).split())[:MAX_PAGE_TEXT]
    except Exception:
        return None


def text_recall(gen, ref):
    """Share of the reference page's words (as a multiset) the generated page
    shows too; None if the reference shows no words or an input is odd."""
    try:
        ref_words = collections.Counter(_words(ref))
        if not ref_words:
            return None
        gen_words = collections.Counter(_words(gen or ""))
        return round(sum((gen_words & ref_words).values()) / sum(ref_words.values()), 4)
    except Exception:
        return None
