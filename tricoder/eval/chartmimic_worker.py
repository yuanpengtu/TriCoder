# Portions adapted from ChartMimic (github.com/ChartMimic/ChartMimic, rev 92ba5b97),
# Apache License 2.0. See THIRD_PARTY_LICENSES.md.
"""Disposable, no-network ChartMimic evaluation worker. Only run through sandbox.

program.txt is {"mode": "generated" | "reference", "name": <case id>,
"split": "direct_600" | "direct_1800", "code": <program text or null>,
"render_fallback": null | "pymupdf"}. "generated" carries the first ```python
block of a completion (null when there is none); "reference" carries the
released ground-truth program. The worker
lays out $PROJECT_PATH as the official repository does and runs, as separate
`python3` processes, what ChartMimic/ChartMimic@92ba5b97 (Apache-2.0) runs:

- generated: post_process/code_checker.py (the code with every savefig/show
  call stripped and `plt.savefig(<pdf>, bbox_inches="tight")` appended; its
  PDF is the official Exec, the "code_pass" filter of
  scripts/direct_mimic/get_results.ipynb), then the four evaluators'
  instrumented runs of post_process/code_interpreter.py's try-wrapped program,
  which code4evaluation scores; the last one (layout) leaves the PDF that
  run_evaluation_highlevel.sh converts at 350 dpi (pdf2image) for the judge,
  saved as render.png when the runtime has poppler (the Python runtime does
  not: "missing_poppler", unless the request opts into the PyMuPDF raster,
  labelled "pymupdf"). A program whose checker run fails is not instrumented
  (code_pass scores 0).
- reference: the four instrumented runs of the ground-truth program.

Each evaluator's _log_* method is ported below: the official prefix + program
+ suffix text, the official file names beside the program, the logged value
parsed back (ast.literal_eval instead of eval: identical on these literals).
result.json carries the logs (zlib+base64 JSON) for the scorer, which applies
the official _calculate_metrics outside sandbox. Differences, all forced by sandbox:
`python3` stands in for the chart-type evaluator's `python` (one interpreter
here); runs are bounded by a 24 s budget inside the 30 s sandbox unit (official:
none; a timed-out run has no log); independent runs share two lanes, each in
its own working directory; and color_utils.filter_color, which needs colormath
(absent in the sandbox runtime), runs on the scorer on the exact list the
instrumented program wrote (a stand-in module returns it unchanged here).
"""

import ast
import base64
import json
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

UNIT = 30.0  # ServiceRenderer(timeout=30): the systemd unit's RuntimeMaxSec
BUDGET = 24.0  # seconds of program runs inside the unit
RUN_LIMIT = 20.0  # one program run (official: unbounded)
RENDER_DPI = 350  # GPT4EvaluationDataset._convert_single_page_pdf_to_png
MAX_REPORT = 60_000  # sandbox_render.MAX_REPORT_BYTES is 64 KiB
MAX_PIXELS = 83_000_000  # sandbox_render.MAX_PIXELS
MAX_PNG_BYTES = 32 * 1024**2  # sandbox_render.MAX_PNG_BYTES
EVALUATORS = ("text", "chart_type", "color", "layout")  # code4evaluation order
DEFAULTS = {"text": [], "chart_type": {}, "color": [], "layout": []}
MODEL_DIR = "results/direct/chart2code_model_DirectAgent_results"

# eval_configs/global_config.py, verbatim (the text prefix imports it).
GLOBAL_CONFIG = r"""texts = []
images = []
markers = []


def reset_texts():
    texts.clear()


def add_text(text):
    texts.append(text)


def get_raw_texts():
    return [item[2] for item in texts]


def get_texts():
    return texts


def reset_images():
    images.clear()

def add_image(image):
    images.append(image)

def get_images():
    return images


def reset_markers():
    markers.clear()

def add_marker(marker):
    markers.append(marker)

def get_markers():
    return markers
"""

# Stand-in for chart2code/utils/evaluator/color_utils.py inside sandbox: the color
# prefix imports filter_color from it. Importing the official module patches
# numpy.asscalar (kept) and imports colormath, which sandbox lacks; the official
# filter_color runs on the scorer, on exactly the list written here.
COLOR_UTILS = """import numpy as np


def patch_asscalar(a):
    return a.item()


setattr(np, "asscalar", patch_asscalar)


def filter_color(color_list):
    return color_list
"""

# chart2code/utils/evaluator/chart_type_evaluator_prefix.py, verbatim.
CHART_TYPE_PREFIX = r"""import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import os
import sys
sys.path.insert(0, os.environ['PROJECT_PATH'])
from matplotlib.projections.polar import PolarAxes
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.axes._base import _process_plot_var_args
import squarify
import networkx.drawing.nx_pylab as nx_pylab
import networkx as nx
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.image import NonUniformImage
from matplotlib.patches import Ellipse, Circle
from matplotlib.tri._tripcolor import tripcolor
from matplotlib_venn._common import VennDiagram
import inspect

called_functions = {}
in_decorator = False

def log_function_specific_for_draw_networkx_labels(func):
    def wrapper(
        G,
        pos,
        labels=None,
        font_size=12,
        font_color="k",
        font_family="sans-serif",
        font_weight="normal",
        alpha=None,
        bbox=None,
        horizontalalignment="center",
        verticalalignment="center",
        ax=None,
        clip_on=True,
    ):
        global drawed_colors
        global in_decorator

        if in_decorator == False:
            in_decorator = True

            file_name = inspect.getfile(func) + "/" + func.__name__
            name = file_name + "-" + func.__name__
            called_functions[name] = called_functions.get(name, 0) + 1

            result = func(
                G,
                pos,
                labels=labels,
                font_size=font_size,
                font_color=font_color,
                font_family=font_family,
                font_weight=font_weight,
                alpha=alpha,
                bbox=bbox,
                horizontalalignment=horizontalalignment,
                verticalalignment=verticalalignment,
                ax=ax,
                clip_on=clip_on
            )

            in_decorator = False
        else:
            return func(
                G,
                pos,
                labels=labels,
                font_size=font_size,
                font_color=font_color,
                font_family=font_family,
                font_weight=font_weight,
                alpha=alpha,
                bbox=bbox,
                horizontalalignment=horizontalalignment,
                verticalalignment=verticalalignment,
                ax=ax,
                clip_on=clip_on
            )
        return result
    return wrapper

def log_function_specific_for_draw_networkx_edges(func):
    def wrapper(
        G,
        pos,
        edgelist=None,
        width=1.0,
        edge_color="k",
        style="solid",
        alpha=None,
        arrowstyle=None,
        arrowsize=10,
        edge_cmap=None,
        edge_vmin=None,
        edge_vmax=None,
        ax=None,
        arrows=None,
        label=None,
        node_size=300,
        nodelist=None,
        node_shape="o",
        connectionstyle="arc3",
        min_source_margin=0,
        min_target_margin=0,
    ):
        global drawed_colors
        global in_decorator

        if in_decorator == False:
            in_decorator = True

            file_name = inspect.getfile(func) + "/" + func.__name__
            name = file_name + "-" + func.__name__
            called_functions[name] = called_functions.get(name, 0) + 1

            result = func(
                G,
                pos,
                edgelist=edgelist,
                width=width,
                edge_color=edge_color,
                style=style,
                alpha=alpha,
                arrowstyle=arrowstyle,
                arrowsize=arrowsize,
                edge_cmap=edge_cmap,
                edge_vmin=edge_vmin,
                edge_vmax=edge_vmax,
                ax=ax,
                arrows=arrows,
                label=label,
                node_size=node_size,
                nodelist=nodelist,
                node_shape=node_shape,
                connectionstyle=connectionstyle,
                min_source_margin=min_source_margin,
                min_target_margin=min_target_margin
            )

            in_decorator = False
        else:
            return func(
                G,
                pos,
                edgelist=edgelist,
                width=width,
                edge_color=edge_color,
                style=style,
                alpha=alpha,
                arrowstyle=arrowstyle,
                arrowsize=arrowsize,
                edge_cmap=edge_cmap,
                edge_vmin=edge_vmin,
                edge_vmax=edge_vmax,
                ax=ax,
                arrows=arrows,
                label=label,
                node_size=node_size,
                nodelist=nodelist,
                node_shape=node_shape,
                connectionstyle=connectionstyle,
                min_source_margin=min_source_margin,
                min_target_margin=min_target_margin
            )
        return result
    return wrapper

def log_function_specific_for_draw_networkx_nodes(func):
    def wrapper(
        G,
        pos,
        nodelist=None,
        node_size=300,
        node_color="#1f78b4",
        node_shape="o",
        alpha=None,
        cmap=None,
        vmin=None,
        vmax=None,
        ax=None,
        linewidths=None,
        edgecolors=None,
        label=None,
        margins=None,      
    ):
        global drawed_colors
        global in_decorator

        if in_decorator == False:
            in_decorator = True

            file_name = inspect.getfile(func) + "/" + func.__name__
            name = file_name + "-" + func.__name__
            called_functions[name] = called_functions.get(name, 0) + 1

            result = func(
                G,
                pos,
                nodelist=nodelist,
                node_size=node_size,
                node_color=node_color,
                node_shape=node_shape,
                alpha=alpha,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                ax=ax,
                linewidths=linewidths,
                edgecolors=edgecolors,
                label=label,
                margins=margins
            )

            in_decorator = False
        else:
            return func(
                G,
                pos,
                nodelist=nodelist,
                node_size=node_size,
                node_color=node_color,
                node_shape=node_shape,
                alpha=alpha,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                ax=ax,
                linewidths=linewidths,
                edgecolors=edgecolors,
                label=label,
                margins=margins
            )
        return result
    return wrapper

def log_function(func):
    def wrapper(*args, **kwargs):
        global in_decorator
        if not in_decorator:
            in_decorator = True
            if len(args) > 0 and type(args[0]) == PolarAxes and func.__name__ == "plot":
                file_name = inspect.getfile(func)
                file_name += "_polar"
            else:
                file_name = inspect.getfile(func)
            name = file_name + "-" + func.__name__
            called_functions[name] = called_functions.get(name, 0) + 1
            result = func(*args, **kwargs)
            in_decorator = False
            return result
        else:
            return func(*args, **kwargs)
    return wrapper

Axes.bar = log_function(Axes.bar)
Axes.barh = log_function(Axes.barh)   # The same as the bar

# _process_plot_var_args._makeline = log_function(_process_plot_var_args._makeline)
Axes.plot = log_function(Axes.plot)     # Special Case for polar plot
Axes.axhline = log_function(Axes.axhline)
Axes.axvline = log_function(Axes.axvline)
Axes.axvspan = log_function(Axes.axvspan)
Axes.axhspan = log_function(Axes.axhspan)
Axes.hlines = log_function(Axes.hlines)
Axes.vlines = log_function(Axes.vlines)

Axes.errorbar = log_function(Axes.errorbar)   # The same as the line

Axes.boxplot = log_function(Axes.boxplot)

Axes.violinplot = log_function(Axes.violinplot)
Axes.violin = log_function(Axes.violin)

Axes.hist = log_function(Axes.hist)

# Axes._fill_between_x_or_y = log_function(Axes._fill_between_x_or_y)
Axes.fill_between = log_function(Axes.fill_between)
Axes.fill_betweenx = log_function(Axes.fill_betweenx)

Axes.scatter = log_function(Axes.scatter)

nx_pylab.draw_networkx_nodes = log_function_specific_for_draw_networkx_nodes(nx_pylab.draw_networkx_nodes)
nx_pylab.draw_networkx_edges = log_function_specific_for_draw_networkx_edges(nx_pylab.draw_networkx_edges)
nx_pylab.draw_networkx_labels = log_function_specific_for_draw_networkx_labels(nx_pylab.draw_networkx_labels)

# nx_pylab.draw_networkx_nodes = log_function_specific_for_draw_networkx_nodes(nx_pylab.draw_networkx_nodes)
# nx_pylab.draw_networkx_edges = log_function_specific_for_draw_networkx_edges(nx_pylab.draw_networkx_edges)
# nx_pylab.draw_networkx_labels = log_function_specific_for_draw_networkx_labels(nx_pylab.draw_networkx_labels)

nx.draw_networkx_nodes = log_function_specific_for_draw_networkx_nodes(nx.draw_networkx_nodes)
nx.draw_networkx_edges = log_function_specific_for_draw_networkx_edges(nx.draw_networkx_edges)
nx.draw_networkx_labels = log_function_specific_for_draw_networkx_labels(nx.draw_networkx_labels)

Axes.quiver = log_function(Axes.quiver)

Axes3D.scatter = log_function(Axes3D.scatter)
Axes3D.plot = log_function(Axes3D.plot)
Axes3D.plot_surface = log_function(Axes3D.plot_surface)
Axes3D.bar3d = log_function(Axes3D.bar3d)
Axes3D.bar = log_function(Axes3D.bar)
Axes3D.add_collection3d = log_function(Axes3D.add_collection3d)

Axes.pie = log_function(Axes.pie)

Axes.fill = log_function(Axes.fill)

squarify.plot = log_function(squarify.plot)

Axes.imshow = log_function(Axes.imshow)
Axes.pcolor = log_function(Axes.pcolor)
NonUniformImage.__init__ = log_function(NonUniformImage.__init__)

Axes.contour = log_function(Axes.contour)
Axes.contourf = log_function(Axes.contourf)

Ellipse.__init__ = log_function(Ellipse.__init__)
Axes.broken_barh = log_function(Axes.broken_barh)

Axes.tripcolor = log_function(Axes.tripcolor)

VennDiagram.__init__ = log_function(VennDiagram.__init__)

Circle.__init__ = log_function(Circle.__init__)

# Axes.plot = log_function(Axes.plot)
# Axes.loglog = log_function(Axes.loglog)
# Axes.scatter = log_function(Axes.scatter)
# Axes.bar = log_function(Axes.bar)
# Axes.barh = log_function(Axes.barh)
# Axes.axhline = log_function(Axes.axhline)
# Axes.axvline = log_function(Axes.axvline)
# Axes.errorbar = log_function(Axes.errorbar)
# Axes.matshow = log_function(Axes.matshow)
# Axes.hist = log_function(Axes.hist)
# Axes.pie = log_function(Axes.pie)
# Axes.boxplot = log_function(Axes.boxplot)
# Axes.arrow = log_function(Axes.arrow)
# Axes.fill_between = log_function(Axes.fill_between)
# Axes.fill_betweenx = log_function(Axes.fill_betweenx)
# Axes.imshow = log_function(Axes.imshow)
# Axes.contour = log_function(Axes.contour)
# Axes.contourf = log_function(Axes.contourf)
# Axes.violinplot = log_function(Axes.violinplot)
# Axes.violin = log_function(Axes.violin)

# squarify.plot = log_function(squarify.plot)
"""

# chart2code/utils/evaluator/color_evaluator_prefix.py, verbatim.
COLOR_PREFIX = r"""import os
import squarify

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import sys
sys.path.insert(0, f'{os.environ["PROJECT_PATH"]}')

import networkx
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import networkx as nx
from matplotlib.axes._base import _process_plot_var_args
from matplotlib.axes._axes import Axes
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.colors as mcolors
import networkx.drawing.nx_pylab as nx_pylab
from matplotlib.projections.polar import PolarAxes
from matplotlib.image import NonUniformImage
from matplotlib.patches import Ellipse,Circle
from matplotlib_venn._common import VennDiagram
import inspect
from chart2code.utils.evaluator.color_utils import filter_color

drawed_colors = []
drawed_objects = {}
in_decorator = False

def convert_color_to_hex(color):
    'Convert color from name, RGBA, or hex to a hex format.'
    try:
        # First, try to convert from color name to RGBA to hex
        if isinstance(color, str):
            # Check if it's already a hex color (start with '#' and length either 7 or 9)
            if color.startswith('#') and (len(color) == 7 or len(color) == 9):
                return color.upper()
            else:
                return mcolors.to_hex(mcolors.to_rgba(color)).upper()
        # Then, check if it's in RGBA format
        elif isinstance(color, (list, tuple, np.ndarray)) and (len(color) == 4 or len(color) == 3):
            return mcolors.to_hex(color).upper()
        else:
            raise ValueError("Unsupported color format")
    except ValueError as e:
        print(color)
        print("Error converting color:", e)
        return None

def log_function_specific_for_draw_networkx_labels(func):
    def wrapper(
        G,
        pos,
        labels=None,
        font_size=12,
        font_color="k",
        font_family="sans-serif",
        font_weight="normal",
        alpha=None,
        bbox=None,
        horizontalalignment="center",
        verticalalignment="center",
        ax=None,
        clip_on=True,
    ):
        global drawed_colors
        global in_decorator

        if in_decorator == False:
            in_decorator = True

            func_name = inspect.getfile(func) + "/" + func.__name__

            result = func(
                G,
                pos,
                labels=labels,
                font_size=font_size,
                font_color=font_color,
                font_family=font_family,
                font_weight=font_weight,
                alpha=alpha,
                bbox=bbox,
                horizontalalignment=horizontalalignment,
                verticalalignment=verticalalignment,
                ax=ax,
                clip_on=clip_on
            )

            for item in result.values():
                color = convert_color_to_hex( item.get_color() )
                drawed_colors.append( func_name + "--" + color )
                drawed_objects[func_name + "--" + color] = item

            in_decorator = False
        else:
            return func(
                G,
                pos,
                labels=labels,
                font_size=font_size,
                font_color=font_color,
                font_family=font_family,
                font_weight=font_weight,
                alpha=alpha,
                bbox=bbox,
                horizontalalignment=horizontalalignment,
                verticalalignment=verticalalignment,
                ax=ax,
                clip_on=clip_on
            )
        return result
    return wrapper

def log_function_specific_for_draw_networkx_edges(func):
    def wrapper(
        G,
        pos,
        edgelist=None,
        width=1.0,
        edge_color="k",
        style="solid",
        alpha=None,
        arrowstyle=None,
        arrowsize=10,
        edge_cmap=None,
        edge_vmin=None,
        edge_vmax=None,
        ax=None,
        arrows=None,
        label=None,
        node_size=300,
        nodelist=None,
        node_shape="o",
        connectionstyle="arc3",
        min_source_margin=0,
        min_target_margin=0,
    ):
        global drawed_colors
        global in_decorator

        if in_decorator == False:
            in_decorator = True

            func_name = inspect.getfile(func) + "/" + func.__name__

            result = func(
                G,
                pos,
                edgelist=edgelist,
                width=width,
                edge_color=edge_color,
                style=style,
                alpha=alpha,
                arrowstyle=arrowstyle,
                arrowsize=arrowsize,
                edge_cmap=edge_cmap,
                edge_vmin=edge_vmin,
                edge_vmax=edge_vmax,
                ax=ax,
                arrows=arrows,
                label=label,
                node_size=node_size,
                nodelist=nodelist,
                node_shape=node_shape,
                connectionstyle=connectionstyle,
                min_source_margin=min_source_margin,
                min_target_margin=min_target_margin
            )

            if type(result) == list:
                for line in result:
                    color = convert_color_to_hex( line.get_facecolor() )
                    drawed_colors.append( func_name + "--" + color )
                drawed_objects[func_name + "--" + color] = result
            else:
                for item in result.get_edgecolors().tolist():
                    color = convert_color_to_hex( item )
                    drawed_colors.append( func_name + "--" + color )
                drawed_objects[func_name + "--" + color] = result   #! Attention

            in_decorator = False
        else:
            return func(
                G,
                pos,
                edgelist=edgelist,
                width=width,
                edge_color=edge_color,
                style=style,
                alpha=alpha,
                arrowstyle=arrowstyle,
                arrowsize=arrowsize,
                edge_cmap=edge_cmap,
                edge_vmin=edge_vmin,
                edge_vmax=edge_vmax,
                ax=ax,
                arrows=arrows,
                label=label,
                node_size=node_size,
                nodelist=nodelist,
                node_shape=node_shape,
                connectionstyle=connectionstyle,
                min_source_margin=min_source_margin,
                min_target_margin=min_target_margin
            )
        return result
    return wrapper

def log_function_specific_for_draw_networkx_nodes(func):
    def wrapper(
        G,
        pos,
        nodelist=None,
        node_size=300,
        node_color="#1f78b4",
        node_shape="o",
        alpha=None,
        cmap=None,
        vmin=None,
        vmax=None,
        ax=None,
        linewidths=None,
        edgecolors=None,
        label=None,
        margins=None,      
    ):
        global drawed_colors
        global in_decorator

        if in_decorator == False:
            in_decorator = True

            func_name = inspect.getfile(func) + "/" + func.__name__

            result = func(
                G,
                pos,
                nodelist=nodelist,
                node_size=node_size,
                node_color=node_color,
                node_shape=node_shape,
                alpha=alpha,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                ax=ax,
                linewidths=linewidths,
                edgecolors=edgecolors,
                label=label,
                margins=margins
            )

            for item in result.get_facecolors().tolist():
                color = convert_color_to_hex( item )
                drawed_colors.append( func_name + "--" + color )
            drawed_objects[func_name + "--" + color] = result

            in_decorator = False
        else:
            return func(
                G,
                pos,
                nodelist=nodelist,
                node_size=node_size,
                node_color=node_color,
                node_shape=node_shape,
                alpha=alpha,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                ax=ax,
                linewidths=linewidths,
                edgecolors=edgecolors,
                label=label,
                margins=margins
            )
        return result
    return wrapper


def log_function_for_3d(func):
    def wrapper(*args, **kwargs):
        global drawed_colors
        global in_decorator

        if in_decorator == False:
            in_decorator = True

            func_name = inspect.getfile(func) + "/" + func.__name__
            
            result = func(*args, **kwargs)

            if func.__name__ == "scatter":
                # check whether cmap is used
                if "cmap" in kwargs and kwargs["cmap"] is not None:
                    print( "cmap is used", kwargs["cmap"] )
                    if type(kwargs["cmap"]) == str:
                        drawed_colors.append( func_name + "_3d--" + kwargs["cmap"] )
                        drawed_objects[func_name + "_3d--" + kwargs["cmap"]] = result
                    else:
                        drawed_colors.append( func_name + "_3d--" + kwargs["cmap"].name )
                        drawed_objects[func_name + "_3d--" + kwargs["cmap"].name] = result
                else:
                    for item in result.get_facecolors().tolist():
                        color = convert_color_to_hex( item )
                        drawed_colors.append( func_name + "_3d--" + color )
                    drawed_objects[func_name + "_3d--" + color] = result   #! Attention
            elif func.__name__ == "plot":
                for line in result:
                    color = convert_color_to_hex( line.get_color() )
                    drawed_colors.append( func_name + "_3d--" + color )
                    drawed_objects[func_name + "_3d--" + color] = line
            elif func.__name__ == "plot_surface":
                if "cmap" in kwargs and kwargs["cmap"] is not None:
                    print( "cmap is used", kwargs["cmap"] )
                    if type(kwargs["cmap"]) == str:
                        drawed_colors.append( func_name + "_3d--" + kwargs["cmap"] )
                        drawed_objects[func_name + "_3d--" + kwargs["cmap"]] = result
                    else:
                        drawed_colors.append( func_name + "_3d--" + kwargs["cmap"].name )  #! Attention
                        drawed_objects[func_name + "_3d--" + kwargs["cmap"].name] = result
                else:
                    colors = result.get_facecolors().tolist()
                    drawed_colors.append( func_name + "_3d--" + convert_color_to_hex( colors[0] ) )
                    drawed_objects[func_name + "_3d--" + convert_color_to_hex( colors[0] )] = result   #! Attention
            elif func.__name__ == "bar3d":
                colors = result.get_facecolors().tolist()
                drawed_colors.append( func_name + "_3d--" + convert_color_to_hex( colors[0] ) )
                drawed_objects[func_name + "_3d--" + convert_color_to_hex( colors[0] )] = result   #! Attention
            elif func.__name__ == "bar":
                for item in result:
                    color = convert_color_to_hex( item.get_facecolor() )
                    drawed_colors.append( func_name + "_3d--" + color )
                    drawed_objects[func_name + "_3d--" + color] = item
            elif func.__name__ == "add_collection3d":
                colors = result.get_facecolors().tolist()
                for color in colors:
                    drawed_colors.append( func_name + "_3d--" + convert_color_to_hex( color ) )
                drawed_objects[func_name + "_3d--" + convert_color_to_hex( color )] = result

            in_decorator = False
        else:
            return func(*args, **kwargs)
        return result
    
    return wrapper

def log_function(func):
    def wrapper(*args, **kwargs):
        global drawed_colors
        global in_decorator

        if in_decorator == False:
            in_decorator = True

            func_name = inspect.getfile(func) + "/" + func.__name__
            
            result = func(*args, **kwargs)

            if func.__name__ == "_makeline":
                color = convert_color_to_hex(result[1]["color"])
                drawed_colors.append( func_name + "--" + color )
                drawed_objects[func_name + "--" + color] = result[0]
            elif func.__name__ == "axhline":
                color = convert_color_to_hex(result.get_color())
                drawed_colors.append( func_name + "--" + color )
                drawed_objects[func_name + "--" + color] = result
            elif func.__name__ == "axvline":
                color = convert_color_to_hex(result.get_color())
                drawed_colors.append( func_name + "--" + color )
                drawed_objects[func_name + "--" + color] = result
            elif func.__name__ == "_fill_between_x_or_y":
                color = convert_color_to_hex(list(result.get_facecolors()[0]))
                drawed_colors.append( func_name + "--" + color )
                drawed_objects[func_name + "--" + color] = result
            elif func.__name__ == "bar":
                for item in result:
                    color = convert_color_to_hex( list(item._original_facecolor))
                    drawed_colors.append( func_name + "--" + color )
                    drawed_objects[func_name + "--" + color] = item
            elif func.__name__ == "scatter" and type(args[0]) != PolarAxes:
                # check whether cmap is used
                if "cmap" in kwargs and kwargs["cmap"] is not None:
                    print( "cmap is used", kwargs["cmap"] )
                    if type(kwargs["cmap"]) == str:
                        drawed_colors.append( func_name + "--" + kwargs["cmap"] )
                        drawed_objects[func_name + "--" + kwargs["cmap"]] = result
                    else:
                        drawed_colors.append( func_name + "--" + kwargs["cmap"].name )  # ! Attention
                        drawed_objects[func_name + "--" + kwargs["cmap"].name] = result
                else:
                    if len( result.get_facecolor() ) != 0:
                        color = convert_color_to_hex(list(result.get_facecolor()[0]))
                        drawed_colors.append( func_name + "--" + color )
                        drawed_objects[func_name + "--" + color] = result
            elif func.__name__ == "pie":
                for item in result[0]:
                    color = convert_color_to_hex( item.get_facecolor() )
                    drawed_colors.append( func_name + "--" + color )
                    drawed_objects[func_name + "--" + color] = item
            elif func.__name__ == "axvspan":
                color = convert_color_to_hex(result.get_facecolor())
                drawed_colors.append( func_name + "--" + color )
                drawed_objects[func_name + "--" + color] = result
            elif func.__name__ == "axhspan":
                color = convert_color_to_hex(result.get_facecolor())
                drawed_colors.append( func_name + "--" + color )
                drawed_objects[func_name + "--" + color] = result
            elif func.__name__ == "hlines":
                for item in result.get_edgecolors():
                    color = convert_color_to_hex( list(item) )
                    drawed_colors.append( func_name + "--" + color )
                drawed_objects[func_name + "--" + color] = result   # ! Attention
            elif func.__name__ == "vlines":
                for item in result.get_edgecolors():
                    color = convert_color_to_hex( list(item) )
                    drawed_colors.append( func_name + "--" + color )
                drawed_objects[func_name + "--" + color] = result   # ! Attention
            elif func.__name__ == "boxplot":
                for item in result["boxes"]:
                    if type(item) == matplotlib.patches.PathPatch:
                        color = convert_color_to_hex( list(item.get_facecolor()) )
                        drawed_colors.append( func_name + "--" + color )
                        drawed_objects[func_name + "--" + color] = item # ! Attention
            elif func.__name__ == "violinplot":
                for item in result["bodies"]:
                    color = convert_color_to_hex( list(item.get_facecolor()[0]) )
                    drawed_colors.append( func_name + "--" + color )
                    drawed_objects[func_name + "--" + color] = item # ! Attention
            elif func.__name__ == "hist":
                tops, bins, patches = result
                if type(patches) != matplotlib.cbook.silent_list:
                    for item in patches:
                        color = convert_color_to_hex( list(item.get_facecolor()) )
                        drawed_colors.append( func_name + "--" + color )
                        drawed_objects[func_name + "--" + color] = item
                else:
                    for container in patches:
                        for item in container:
                            color = convert_color_to_hex( list(item.get_facecolor()) )
                            drawed_colors.append( func_name + "--" + color )
                            drawed_objects[func_name + "--" + color] = item
            elif func.__name__ == "quiver":
                for item in result.get_facecolors().tolist():
                    color = convert_color_to_hex( item )
                    drawed_colors.append( func_name + "--" + color )
                drawed_objects[func_name + "--" + color] = result   #! Attention
            elif func.__name__ == "plot" and len(args) > 0 and type(args[0]) == PolarAxes:
                lines = result
                for line in lines:
                    color = convert_color_to_hex( line.get_color() )
                    # print("color", color)
                    drawed_colors.append( func_name + "_polar" + "--" + color )
                    drawed_objects[func_name + "_polar" + "--" + color] = line
            elif func.__name__ == "scatter" and type(args[0]) == PolarAxes:
                # check whether cmap is used
                if "cmap" in kwargs and kwargs["cmap"] is not None:
                    print( "cmap is used", kwargs["cmap"] )
                    if type(kwargs["cmap"]) == str:
                        drawed_colors.append( func_name + "_polar" + "--" + kwargs["cmap"] )
                        drawed_objects[func_name + "_polar--" + kwargs["cmap"]] = result
                    else:
                        drawed_colors.append( func_name + "_polar" + "--" + kwargs["cmap"].name )
                        drawed_objects[func_name + "_polar" + "--" + kwargs["cmap"].name] = result
                else:
                    if len( result.get_facecolor() ) != 0:
                        color = convert_color_to_hex(list(result.get_facecolor()[0]))
                        drawed_colors.append( func_name + "_polar" + "--" + color )
                        drawed_objects[func_name + "_polar" + "--" + color] = result   #! Attention
            elif func.__name__ == "plot" and "squarify" in func_name:
                # get ax
                ax = result
                # get container
                containers = ax.containers
                for container in containers:
                    for item in container:
                        color = convert_color_to_hex( list(item.get_facecolor()) )
                        drawed_colors.append( func_name + "_squarify" + "--" + color )
                        drawed_objects[func_name + "_squarify" + "--" + color] = item
            elif func.__name__ == "imshow":
                colormap = result.get_cmap().name
                drawed_colors.append( func_name + "--" + colormap )
                drawed_objects[func_name + "--" + colormap] = result    #! Attention
            elif func.__name__ == "pcolor":
                colormap = result.get_cmap().name
                drawed_colors.append( func_name + "--" + colormap )
                drawed_objects[func_name + "--" + colormap] = result    #! Attention
            elif func.__name__ == "contour":
                colormap = result.get_cmap().name
                drawed_colors.append( func_name + "--" + colormap )
                drawed_objects[func_name + "--" + colormap] = result    #! Attention
            elif func.__name__ == "contourf":
                colormap = result.get_cmap().name
                drawed_colors.append( func_name + "--" + colormap )
                drawed_objects[func_name + "--" + colormap] = result    #! Attention
            elif func.__name__ == "fill":
                patches = result
                for patch in patches:
                    color = convert_color_to_hex( list(patch.get_facecolor()) )
                    drawed_colors.append( func_name + "--" + color )
                    drawed_objects[func_name + "--" + color] = patch
            elif func.__name__ == "__init__" and type(args[0]) == NonUniformImage:
                colormap = args[0].get_cmap().name
                drawed_colors.append( func_name + "--" + colormap )
                drawed_objects[func_name + "--" + colormap] = args[0]
            elif func.__name__ == "broken_barh":
                colors = result.get_facecolors().tolist()
                for color in colors:
                    drawed_colors.append( func_name + "--" + convert_color_to_hex( color ) )
                drawed_objects[func_name + "--" + convert_color_to_hex( color )] = result
            elif func.__name__ == "__init__" and type(args[0]) == Ellipse:
                color = convert_color_to_hex( args[0].get_facecolor() )
                drawed_colors.append( func_name + "--" + color )
                drawed_objects[func_name + "--" + color] = args[0]
            elif func.__name__ == "tripcolor":
                colormap = result.get_cmap().name
                drawed_colors.append( func_name + "--" + colormap )
                drawed_objects[func_name + "--" + colormap] = result    #! Attention
            elif func.__name__ == "__init__" and type(args[0]) == VennDiagram:
                for item in args[0].patches:
                    color = convert_color_to_hex( item.get_facecolor() )
                    drawed_colors.append( func_name + "--" + color )
                drawed_objects[func_name + "--" + color] = args[0]
            elif func.__name__ == "__init__" and type(args[0]) == Circle:
                color = convert_color_to_hex( args[0].get_facecolor() )
                drawed_colors.append( func_name + "--" + color )
                drawed_objects[func_name + "--" + color] = args[0]
            in_decorator = False
        else:
            return func(*args, **kwargs)
        return result
    
    return wrapper

def update_drawed_colors(drawed_obejcts):
    drawed_colors = []
    for name, obj in drawed_objects.items():
        func_name = name.split("--")[0]
        color = name.split("--")[1]

        if "/_makeline" in func_name:
            color = convert_color_to_hex(obj.get_color())
            drawed_colors.append( func_name + "--" + color )
        elif "/axhline" in func_name:
            color = convert_color_to_hex(obj.get_color())
            drawed_colors.append( func_name + "--" + color )
        elif "/axvline" in func_name:
            color = convert_color_to_hex(obj.get_color())
            drawed_colors.append( func_name + "--" + color )
        elif "/_fill_between_x_or_y" in func_name:
            color = convert_color_to_hex(list(obj.get_facecolors()[0]))
            drawed_colors.append( func_name + "--" + color )
        elif "/bar" in func_name and "_3d" not in func_name:
            color = convert_color_to_hex( list(obj._original_facecolor))
            drawed_colors.append( func_name + "--" + color )
        elif "/scatter" in func_name and "polar" not in func_name and "3d" not in func_name:
            # check whether cmap is used by checking whether color is hex
            if color.startswith("#") == False:
                drawed_colors.append( func_name + "--" + color )
            else:
                if len( obj.get_facecolor() ) != 0:
                    color = convert_color_to_hex(list(obj.get_facecolor()[0]))
                    drawed_colors.append( func_name + "--" + color )
        elif "/pie" in func_name:
            color = convert_color_to_hex( obj.get_facecolor() )
            drawed_colors.append( func_name + "--" + color )
        elif "/axvspan" in func_name:
            color = convert_color_to_hex(obj.get_facecolor())
            drawed_colors.append( func_name + "--" + color )
        elif "/axhspan" in func_name:
            color = convert_color_to_hex(obj.get_facecolor())
            drawed_colors.append( func_name + "--" + color )
        elif "/hlines" in func_name:
            for item in obj.get_edgecolors():
                color = convert_color_to_hex( list(item) )
                drawed_colors.append( func_name + "--" + color )
        elif "/vlines" in func_name:
            for item in obj.get_edgecolors():
                color = convert_color_to_hex( list(item) )
                drawed_colors.append( func_name + "--" + color )
        elif "/boxplot" in func_name:
            color = convert_color_to_hex( list(obj.get_facecolor()) )
            drawed_colors.append( func_name + "--" + color )
        elif "/violinplot" in func_name:
            color = convert_color_to_hex( list(obj.get_facecolor()[0]) )
            drawed_colors.append( func_name + "--" + color )
        elif "/hist" in func_name:
            color = convert_color_to_hex( list(obj.get_facecolor()) )
            drawed_colors.append( func_name + "--" + color )
        elif "/quiver" in func_name:
            for item in obj.get_facecolors().tolist():
                color = convert_color_to_hex( item )
                drawed_colors.append( func_name + "--" + color )
        elif "/plot" in func_name and "polar" in func_name:
            color = convert_color_to_hex( obj.get_color() )
            drawed_colors.append( func_name + "_polar--" + color )
        elif "/scatter" in func_name and "polar" in func_name:
            # check whether cmap is used by checking whether color is hex
            if color.startswith("#") == False:
                drawed_colors.append( func_name + "_polar--" + color )
            else:
                if len( obj.get_facecolor() ) != 0:
                    color = convert_color_to_hex(list(obj.get_facecolor()[0]))
                    drawed_colors.append( func_name + "_polar--" + color )
        elif "/plot" in func_name and "_squarify" in func_name:
            color = convert_color_to_hex( list(obj.get_facecolor()) )
            drawed_colors.append( func_name + "--" + color )
        elif "/imshow" in func_name:
            colormap = obj.get_cmap().name
            drawed_colors.append( func_name + "--" + colormap )
        elif "/pcolor" in func_name:
            colormap = obj.get_cmap().name
            drawed_colors.append( func_name + "--" + colormap )
        elif "/contour" in func_name:
            colormap = obj.get_cmap().name
            drawed_colors.append( func_name + "--" + colormap )
        elif "/contourf" in func_name:
            colormap = obj.get_cmap().name
            drawed_colors.append( func_name + "--" + colormap )
        elif "/fill" in func_name:
            color = convert_color_to_hex( list(obj.get_facecolor()) )
            drawed_colors.append( func_name + "--" + color )
        elif "/__init__" in func_name and type(obj) == NonUniformImage:
            colormap = obj.get_cmap().name
            drawed_colors.append( func_name + "--" + colormap )
        elif "/broken_barh" in func_name:
            colors = obj.get_facecolors().tolist()
            for color in colors:
                drawed_colors.append( func_name + "--" + convert_color_to_hex( color ) )
        elif "/__init__" in func_name and type(obj) == Ellipse:
            color = convert_color_to_hex( obj.get_facecolor() )
            drawed_colors.append( func_name + "--" + color )
        elif "/tripcolor" in func_name:
            colormap = obj.get_cmap().name
            drawed_colors.append( func_name + "--" + colormap )
        elif "/__init__" in func_name and type(obj) == VennDiagram:
            for item in obj.patches:
                color = convert_color_to_hex( item.get_facecolor() )
                drawed_colors.append( func_name + "--" + color )
        elif "/__init__" in func_name and type(obj) == Circle:
            color = convert_color_to_hex( obj.get_facecolor() )
            drawed_colors.append( func_name + "--" + color )
        elif "/scatter" in func_name and "3d" in func_name:
            # check whether cmap is used by checking whether color is hex
            if color.startswith("#") == False:
                drawed_colors.append( func_name + "_3d--" + color )
            else:
                for item in obj.get_facecolors().tolist():
                    color = convert_color_to_hex( item )
                    drawed_colors.append( func_name + "_3d--" + color )
        elif "/plot" in func_name and "3d" in func_name and "plot_surface" not in func_name:
            color = convert_color_to_hex( obj.get_color() )
            drawed_colors.append( func_name + "_3d--" + color )
        elif "/plot_surface" in func_name:
            if color.startswith("#") == False:
                drawed_colors.append( func_name + "_3d--" + color )
            else:
                colors = obj.get_facecolors().tolist()
                drawed_colors.append( func_name + "_3d--" + convert_color_to_hex( colors[0] ) )
        elif "/bar3d" in func_name:
            colors = obj.get_facecolors().tolist()
            drawed_colors.append( func_name + "_3d--" + convert_color_to_hex( colors[0] ) )
        elif "/bar" in func_name and "3d" in func_name:
            color = convert_color_to_hex( obj.get_facecolor() )
            drawed_colors.append( func_name + "_3d--" + color )
        elif "/add_collection3d" in func_name:
            colors = obj.get_facecolors().tolist()
            for color in colors:
                drawed_colors.append( func_name + "_3d--" + convert_color_to_hex( color ) )
        elif "/draw_networkx_labels" in func_name:
            color = convert_color_to_hex( obj.get_color() )
            drawed_colors.append( func_name + "--" + color )
        elif "/draw_networkx_edges" in func_name:
            if type(obj) == list:
                for line in obj:
                    color = convert_color_to_hex( line.get_facecolor() )
                    drawed_colors.append( func_name + "--" + color )
            else:
                for item in obj.get_edgecolors().tolist():
                    color = convert_color_to_hex( item )
                    drawed_colors.append( func_name + "--" + color )
        elif "/draw_networkx_nodes" in func_name:
            for item in obj.get_facecolors().tolist():
                color = convert_color_to_hex( item )
                drawed_colors.append( func_name + "--" + color )
    
    drawed_colors = list(set(drawed_colors))

    return drawed_colors

_process_plot_var_args._makeline = log_function(_process_plot_var_args._makeline)
Axes.bar = log_function(Axes.bar)
Axes.scatter = log_function(Axes.scatter)
Axes.axhline = log_function(Axes.axhline)
Axes.axvline = log_function(Axes.axvline)
Axes._fill_between_x_or_y = log_function(Axes._fill_between_x_or_y)
Axes.pie = log_function(Axes.pie)
Axes.axvspan = log_function(Axes.axvspan)
Axes.axhspan = log_function(Axes.axhspan)
Axes.hlines = log_function(Axes.hlines)
Axes.vlines = log_function(Axes.vlines)
Axes.boxplot = log_function(Axes.boxplot)
Axes.violinplot = log_function(Axes.violinplot)
Axes.hist = log_function(Axes.hist)
# Axes.plot = log_function(Axes.plot)
PolarAxes.plot = log_function(PolarAxes.plot)
Axes.quiver = log_function(Axes.quiver)
Axes.imshow = log_function(Axes.imshow)
Axes.pcolor = log_function(Axes.pcolor)
Axes.contour = log_function(Axes.contour)
Axes.contourf = log_function(Axes.contourf)
Axes.fill = log_function(Axes.fill)
NonUniformImage.__init__ = log_function(NonUniformImage.__init__)
Ellipse.__init__ = log_function(Ellipse.__init__)
Axes.broken_barh = log_function(Axes.broken_barh)

nx_pylab.draw_networkx_nodes = log_function_specific_for_draw_networkx_nodes(nx_pylab.draw_networkx_nodes)
nx_pylab.draw_networkx_edges = log_function_specific_for_draw_networkx_edges(nx_pylab.draw_networkx_edges)
nx_pylab.draw_networkx_labels = log_function_specific_for_draw_networkx_labels(nx_pylab.draw_networkx_labels)

nx.draw_networkx_nodes = log_function_specific_for_draw_networkx_nodes(nx.draw_networkx_nodes)
nx.draw_networkx_edges = log_function_specific_for_draw_networkx_edges(nx.draw_networkx_edges)
nx.draw_networkx_labels = log_function_specific_for_draw_networkx_labels(nx.draw_networkx_labels)


squarify.plot = log_function(squarify.plot)

Axes3D.scatter = log_function_for_3d(Axes3D.scatter)
Axes3D.plot = log_function_for_3d(Axes3D.plot)
Axes3D.plot_surface = log_function_for_3d(Axes3D.plot_surface)
Axes3D.bar3d = log_function_for_3d(Axes3D.bar3d)
Axes3D.bar = log_function_for_3d(Axes3D.bar)
Axes3D.add_collection3d = log_function_for_3d(Axes3D.add_collection3d)

Axes.tripcolor = log_function(Axes.tripcolor)

VennDiagram.__init__ = log_function(VennDiagram.__init__)

Circle.__init__ = log_function(Circle.__init__)
"""


# post_process/code_checker.py and code_interpreter.py _muti_process_run: the
# program text written for one response (`code` is extract_code(...)[0]).
def checker_program(code, output_file):
    code = re.sub(r"plt\.savefig\(.*\n*", "", code, flags=re.S)
    code = re.sub(r"plt.show\(.*\n*", "", code, flags=re.S)
    code = code.strip() + '\nplt.savefig("{}", bbox_inches="tight")'.format(
        output_file.replace(".py", f".pdf")  # noqa: F541 -- verbatim
    )
    return code


def interpreter_program(code, output_file):
    code = code.replace("\n", "\n    ")
    code = re.sub(r"plt\.savefig\(.*\n*", "", code, flags=re.S)
    code = re.sub(r"plt.show\(.*\n*", "", code, flags=re.S)
    code = (
        "try:\n    "
        + code.strip()
        + '\nexcept Exception as e:\n    pass\nplt.savefig("{}", bbox_inches="tight")'.format(
            output_file.replace(".py", f".pdf")  # noqa: F541 -- verbatim
        )
    )
    return code


# text_evaluator.py TextEvaluator(use_position=False, use_axs=False).
def text_prefix(project):
    return f"""
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import sys
sys.path.insert(0, '{project}')
import eval_configs.global_config as global_config
global_config.reset_texts()
from matplotlib.backends.backend_pdf import RendererPdf

drawed_texts = []

def log_function(func):
    def wrapper(*args, **kwargs):
        global drawed_texts

        object = args[0]
        x = args[2]
        y = args[3]
        x_rel = ( x / object.width / 72 ) * 100
        y_rel = ( y / object.height / 72 ) * 100
        s = args[4]

        drawed_texts.append( (x, y, x_rel, y_rel, s) )
        return func(*args, **kwargs)

    return wrapper

RendererPdf.draw_text = log_function(RendererPdf.draw_text)
"""


def text_suffix(output_file):
    return f"""
# print("drawed_texts", drawed_texts)
with open('{output_file}', 'w') as f:
    f.write(str(drawed_texts))
"""


def ax_ticks_deletion_code():
    return """
all_axes = plt.gcf().get_axes()
for ax in all_axes:
    ax.set_xticks([])
    ax.set_yticks([])
"""


def text_code(code, code_file, project):
    """TextEvaluator._log_texts up to the run."""
    prefix = text_prefix(project)
    output_file = code_file.replace(".py", "_log_texts.txt")
    suffix = text_suffix(output_file)
    code = prefix + code + suffix
    # use_axs == False: find plt.savefig and append code before it
    savefig_idx = code.find("plt.savefig")
    code = code[:savefig_idx] + ax_ticks_deletion_code() + code[savefig_idx:]
    return code, code_file.replace(".py", "_log_texts.py"), output_file


# chart_type_evaluator.py ChartTypeEvaluator.
def chart_type_suffix(output_file):
    return f"""
# print(called_functions)
with open('{output_file}', 'w') as f:
    f.write(str(called_functions))
"""


def chart_type_code(code, code_file, project):
    """ChartTypeEvaluator._get_chart_types up to the run."""
    output_file = code_file.replace(".py", "_log_chart_types.txt")
    code = CHART_TYPE_PREFIX + code + chart_type_suffix(output_file)
    return code, code_file.replace(".py", "_log_chart_types.py"), output_file


# color_evaluator.py ColorEvaluator.
def color_suffix(output_file):
    return f"""
drawed_colors = list(set(drawed_colors))
drawed_colors = update_drawed_colors(drawed_objects)
if len(drawed_colors) > 10:
    drawed_colors = filter_color(drawed_colors)
# print("drawed_colors", drawed_colors)
# print("len(drawed_colors)", len(drawed_colors))
# print("Length of drawed_obejcts", len(drawed_objects))
# print("drawed_objects", drawed_objects)
with open('{output_file}', 'w') as f:
    f.write(str(drawed_colors))
"""


def color_code(code, code_file, project):
    """ColorEvaluator._log_colors up to the run."""
    output_file = code_file.replace(".py", "_log_colors.txt")
    code = COLOR_PREFIX + code + color_suffix(output_file)
    return code, code_file.replace(".py", "_log_colors.py"), output_file


# layout_evaluator.py LayoutEvaluator.
def layout_prefix(project):
    return f"""
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import sys
sys.path.insert(0, '{project}')
"""


def layout_suffix(output_file):
    return f"""

def get_gridspec_layout_info(fig):
    layout_info = {{}}
    for ax in fig.axes:
        spec = ax.get_subplotspec()
        if spec is None:
            continue
        gs = spec.get_gridspec()
        nrows, ncols = gs.get_geometry()
        row_start, row_end = spec.rowspan.start, spec.rowspan.stop - 1  # Zero-based and inclusive
        col_start, col_end = spec.colspan.start, spec.colspan.stop - 1  # Zero-based and inclusive
        layout_info[ax] = dict(nrows=nrows, ncols=ncols, row_start=row_start, row_end=row_end, col_start=col_start, col_end=col_end)
    # print(layout_info)
    layout_info = list(layout_info.values())
    return layout_info

layout_info = get_gridspec_layout_info(fig=plt.gcf())
with open('{output_file}', 'w') as f:
    f.write(str(layout_info))
"""


def layout_suffix_special_for_graph(output_file):
    return f"""
def get_gridspec_layout_info(fig):
    layout_info = {{}}
    for ax in fig.axes:
        layout_info[ax] = dict(nrows=1, ncols=1, row_start=0, row_end=1, col_start=0, col_end=1)
    # print(layout_info)
    layout_info = list(layout_info.values())
    return layout_info

layout_info = get_gridspec_layout_info(fig=plt.gcf())
with open('{output_file}', 'w') as f:
    f.write(str(layout_info))
"""


def layout_code(code, code_file, project):
    """LayoutEvaluator._log_layouts up to the run."""
    output_file = code_file.replace(".py", "_log_layouts.txt")
    if "/graph" in code_file:
        suffix = layout_suffix_special_for_graph(output_file)
    else:
        suffix = layout_suffix(output_file)
    code = layout_prefix(project) + code + suffix
    return code, code_file.replace(".py", "_log_layouts.py"), output_file


INSTRUMENT = {
    "text": text_code,
    "chart_type": chart_type_code,
    "color": color_code,
    "layout": layout_code,
}


class Runner:
    """Bounded `python3 <file>` runs, two at a time (the sandbox VM has two CPUs)."""

    def __init__(self, root):
        self.root, self.start = root, time.monotonic()
        self.lanes = ThreadPoolExecutor(max_workers=2)
        self.environment = {**os.environ, "PROJECT_PATH": str(root / "ChartMimic")}

    def run(self, label, path):
        """Run one program file; the official os.system ignores its status."""
        cwd = self.root / "cwd" / label  # the official cwd is $PROJECT_PATH
        cwd.mkdir(parents=True, exist_ok=True)
        remaining = min(RUN_LIMIT, BUDGET - (time.monotonic() - self.start))
        record = {"status": "timeout", "seconds": 0.0, "error": None}
        if remaining < 1:
            return record
        began = time.monotonic()
        with (cwd / "output.log").open("wb") as log:
            process = subprocess.Popen(
                [sys.executable, str(path)],
                cwd=cwd,
                env=self.environment,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                status = process.wait(timeout=remaining)
                record["status"] = "ok" if status == 0 else "error"
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        record["seconds"] = round(time.monotonic() - began, 2)
        if record["status"] != "ok":
            with (cwd / "output.log").open("rb") as log:
                log.seek(max(0, log.seek(0, 2) - 600))
                record["error"] = log.read().decode(errors="replace")[-400:]
        return record

    def instrumented(self, evaluator, code_file):
        """One evaluator's _log_* method: write, run, read back, clean up."""
        with open(code_file, "r") as f:
            lines = f.readlines()
        code = "".join(lines)
        code, program_file, output_file = INSTRUMENT[evaluator](
            code, code_file, str(self.root / "ChartMimic")
        )
        with open(program_file, "w") as f:
            f.write(code)
        record = self.run(evaluator, program_file)
        value, record["log"] = DEFAULTS[evaluator], "missing"
        if record["status"] != "timeout" and os.path.exists(output_file):
            with open(output_file, "r") as f:
                text = f.read()
            try:
                value, record["log"] = ast.literal_eval(text), "ok"
            except (ValueError, SyntaxError, MemoryError, RecursionError):
                record["log"] = "unparsable"
            os.remove(output_file)
        os.remove(program_file)
        return value, record

    def phase(self, jobs):
        return [future.result() for future in [self.lanes.submit(*j) for j in jobs]]


def project(root, split, name):
    """$PROJECT_PATH with what the instrumented programs import."""
    base = root / "ChartMimic"
    for relative, text in (
        ("eval_configs/global_config.py", GLOBAL_CONFIG),
        ("chart2code/utils/evaluator/color_utils.py", COLOR_UTILS),
    ):
        (base / relative).parent.mkdir(parents=True, exist_ok=True)
        (base / relative).write_text(text)
    for directory in (
        "dataset/" + split,
        MODEL_DIR + "/direct",
        MODEL_DIR + "/direct_checker",
    ):
        (base / directory).mkdir(parents=True, exist_ok=True)
    return base


def pack(logs):
    """zlib+base64 JSON: the sandbox's stock Python inside the 64 KiB report."""
    return base64.b64encode(
        zlib.compress(json.dumps(logs, ensure_ascii=False).encode(), 9)
    ).decode()


def publish(report, root):
    """result.json, the sandbox report channel; logs past its limit are dropped."""
    if len(json.dumps(report)) > MAX_REPORT:
        report = {**report, "logs": None, "oversize": True}
    (root / "result.json").write_text(json.dumps(report))


def render(pdf, root, fallback, seconds):
    """The judge's PNG: pdf2image at 350 dpi; poppler is not in every runtime."""
    if not pdf.is_file():
        return {"status": "no_pdf"}
    if seconds < 2:
        return {"status": "no_time"}
    try:
        if shutil.which("pdftoppm") and shutil.which("pdfinfo"):
            from pdf2image import convert_from_path

            images = convert_from_path(str(pdf), dpi=RENDER_DPI, timeout=seconds)
            image, backend = images[0], "pdf2image-poppler"
        elif fallback == "pymupdf":  # opt-in substitute, labelled in every report
            import fitz
            from PIL import Image

            with fitz.open(str(pdf)) as document:
                pixmap = document[0].get_pixmap(dpi=RENDER_DPI, alpha=False)
                image = Image.frombytes(
                    "RGB", (pixmap.width, pixmap.height), pixmap.samples
                )
            backend = "pymupdf"
        else:
            return {"status": "missing_poppler"}
    except Exception as error:  # an unreadable PDF has no judge image
        return {"status": "error", "error": repr(error)[-300:]}
    if image.width * image.height > MAX_PIXELS:
        return {"status": "oversize", "size": list(image.size), "backend": backend}
    try:
        image.convert("RGB").save(root / "render.png", compress_level=1)
    except OSError:  # RLIMIT_FSIZE
        (root / "render.png").unlink(missing_ok=True)
    if (
        not (root / "render.png").is_file()
        or (root / "render.png").stat().st_size > MAX_PNG_BYTES
    ):
        (root / "render.png").unlink(missing_ok=True)
        return {"status": "oversize", "size": list(image.size), "backend": backend}
    return {"status": "ok", "size": list(image.size), "backend": backend}


def generated(request, root):
    name, code = request["name"], request["code"]
    base = project(root, request["split"], name)
    report = {"mode": "generated", "name": name, "code_found": bool(code)}
    report.update(executed=False, runs={}, logs=None, render={"status": "skipped"})
    if not code:  # code_checker skips it; every metric of the row is 0
        return report
    runner = Runner(root)
    checker_file = str(base / MODEL_DIR / "direct_checker" / (name + ".py"))
    with open(checker_file, "w") as f:
        f.write(checker_program(code, checker_file))
    code_file = str(base / MODEL_DIR / "direct" / (name + ".py"))
    with open(code_file, "w") as f:
        f.write(interpreter_program(code, code_file))
    checker, (text, text_record) = runner.phase(
        [
            (runner.run, "checker", checker_file),
            (runner.instrumented, "text", code_file),
        ]
    )
    report["runs"].update(checker=checker, text=text_record)
    report["executed"] = checker["status"] != "timeout" and os.path.exists(
        checker_file.replace(".py", ".pdf")
    )
    if report["executed"]:
        logs = {"text": text}
        for evaluator, (value, record) in zip(
            ("chart_type", "color"),
            runner.phase(
                [(runner.instrumented, e, code_file) for e in ("chart_type", "color")]
            ),
        ):
            logs[evaluator], report["runs"][evaluator] = value, record
        logs["layout"], report["runs"]["layout"] = runner.instrumented(
            "layout", code_file
        )
        report["logs"] = pack(logs)
        # Exec and the logs survive a unit stopped while rendering.
        publish({**report, "render": {"status": "pending"}}, root)
        report["render"] = render(
            Path(code_file.replace(".py", ".pdf")),
            root,
            request.get("render_fallback"),
            UNIT - 3 - (time.monotonic() - runner.start),
        )
    report["seconds"] = round(time.monotonic() - runner.start, 2)
    return report


def reference(request, root):
    name = request["name"]
    base = project(root, request["split"], name)
    code_file = str(base / "dataset" / request["split"] / (name + ".py"))
    with open(code_file, "w") as f:
        f.write(request["code"])
    runner = Runner(root)
    logs, runs = {}, {}
    for pair in (("text", "chart_type"), ("color", "layout")):
        results = runner.phase([(runner.instrumented, e, code_file) for e in pair])
        for evaluator, (value, record) in zip(pair, results):
            logs[evaluator], runs[evaluator] = value, record
    report = {"mode": "reference", "name": name, "runs": runs, "logs": pack(logs)}
    report["seconds"] = round(time.monotonic() - runner.start, 2)
    return report


MODES = {"generated": generated, "reference": reference}


def main() -> None:
    if os.environ.get("VINCICODER_SANDBOX") != "1" or Path.cwd() != Path("/job"):
        raise RuntimeError("ChartMimic worker requires the isolated /job sandbox")
    resource.setrlimit(resource.RLIMIT_CPU, (25, 25))
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_PNG_BYTES, MAX_PNG_BYTES))
    resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
    request = json.loads(Path("program.txt").read_text())
    publish(MODES[request["mode"]](request, Path.cwd()), Path.cwd())


if __name__ == "__main__":
    main()
