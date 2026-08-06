"""
MRI Course - Final Project (361.2.6501)
Brain Tumor Segmentation

Or Berebi      - 204327886
Yhonatan Gayer - 316389592

One place that decides how big the text in a figure comes out on the page.

The rule: a figure must be drawn at the physical width it will occupy in the
report. Anything else is scaled by \\includegraphics, and the text is scaled with
it. Drawing a 16 inch figure and placing it in a 5 inch column shrinks 10 pt type
to 3 pt, which is what happened to the first version of every figure here.

The report is a4paper with 2.5 cm margins, so the text block is 16 cm = 6.3 in.
`width(frac)` gives the figure width in inches for a figure included at
`frac * \\linewidth`, and the fonts below are set in points that survive
unscaled, matching the 10 pt body text of the report.

That rule only holds if the saved PNG is actually `figsize` inches wide, which is
why `savefig.bbox` is NOT "tight" here. A tight bbox re-crops the canvas to
whatever the labels happen to need, so the file comes out at some other width and
\\includegraphics scales it by an arbitrary factor - putting the text size back
under the control of the longest tick label. It cost us exactly that: with a tight
bbox, dice_by_grade.png saved at 4.20 in against the 3.09 in it asked for, so at
`width=0.49\\linewidth` its 10 pt type printed at 7.4 pt, while dice_vs_size.png
next to it printed at 10 pt. Constrained layout is on instead: it fits the labels
*inside* the requested figsize rather than growing the figure to suit them.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# \showthe\textwidth in the report gives 16 cm.
TEXT_WIDTH_IN = 16.0 / 2.54

# Points. The report body is 11 pt; captions render around 10 pt. Figure text at
# 9-10 pt sits with the caption instead of disappearing under it.
BASE = 10
SMALL = 9

# One resolution for every figure in the report. Three different values used to be
# scattered across the plotting helpers (150, 200, 300), which made the box plots
# visibly softer than the panels beside them on the same page.
DPI = 200


def width(frac=1.0):
    """Figure width in inches for something included at frac * \\linewidth."""
    return TEXT_WIDTH_IN * frac


def apply():
    """Set the rcParams every figure in this project is drawn with."""
    plt.rcParams.update({
        "font.size": BASE,
        "axes.titlesize": BASE,
        "axes.labelsize": BASE,
        "xtick.labelsize": SMALL,
        "ytick.labelsize": SMALL,
        "legend.fontsize": SMALL,
        "figure.titlesize": BASE + 1,
        "axes.linewidth": 0.8,
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.2,
        # see the module docstring: "standard", never "tight", so the file is the
        # width the caller asked for and \includegraphics renders it 1:1
        "savefig.bbox": "standard",
        "savefig.dpi": DPI,
        # fit the labels inside that width instead of growing the canvas
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.h_pad": 0.02,
        "figure.constrained_layout.w_pad": 0.02,
    })
