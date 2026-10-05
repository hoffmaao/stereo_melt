r"""Repeat-elevation observations as a graph, and their joint adjustment.

:class:`EpochGraph` holds epoch nodes (DEM strips, altimetry passes, sounder
flights), pixel nodes (the surface) and the observations joining them, plus
smooth correction fields (:class:`GridField`, e.g. the firn air content a
thickness observation sees); :func:`adjust` solves every epoch's datum together
with the surface and the fields. See :mod:`.epoch_graph` for the model and the
on-disk format, :mod:`.adjust` for the solver.
"""
from .adjust import GraphSolution, adjust
from .epoch_graph import (EpochGraph, GridField, NodeModel, TimeBasis, hat_basis, linear_basis,
                          node_models_table)

__all__ = ["EpochGraph", "GraphSolution", "GridField", "NodeModel", "TimeBasis", "adjust", "hat_basis",
           "linear_basis", "node_models_table"]
