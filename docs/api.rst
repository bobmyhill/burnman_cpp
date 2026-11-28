API reference
=============

The entries below are imported from the installed native package during the
documentation build. They focus on candidate discovery and reusable saved
calculations; standard material concepts are introduced in :doc:`materials`.
All functions are available from ``burnman_cpp``.

.. currentmodule:: burnman_cpp

Model sets and property selection
---------------------------------

.. autofunction:: burnman_cpp.minerals.load_dataset
.. autofunction:: burnman_cpp.minerals.available_phase_names
.. autoclass:: burnman_cpp.minerals.model_sets.ModelSet
   :members: to_dict

The :doc:`model_sets` and :doc:`properties` guides describe selection and
response conventions. The entries below follow the calculation, plotting,
refinement, gridding and contour workflows in the navigation.

Materials and equilibrium
-------------------------

.. autoclass:: EquilibratedComposite
   :members: set_state, snapshot

.. autofunction:: stable_equilibrium

.. autoclass:: PhaseDiagramSettings
   :members: to_dict, from_dict

Drawing phase diagrams
----------------------

.. autofunction:: phase_diagram
.. autofunction:: phase_diagram_field_polygons
.. autofunction:: plot_phase_diagram

.. autoclass:: PhaseDiagramResult
   :members: to_dict, from_dict

Refinement and local recalculation
----------------------------------

.. autofunction:: refine_phase_diagram
.. autofunction:: calculate_phase_diagram_patch
.. autofunction:: merge_phase_diagrams
.. autofunction:: phase_diagram_problem_regions
.. autofunction:: phase_diagram_field_regions

Equilibrium grids and reconstruction
------------------------------------

.. autofunction:: phase_diagram_grid
.. autofunction:: phase_diagram_grid_chunks
.. autofunction:: load_property_grid_chunks
.. autofunction:: retry_property_grid_chunks
.. autofunction:: save_property_grid
.. autofunction:: load_property_grid
.. autofunction:: evaluate_property_grid
.. autofunction:: reconstruct_assemblage
.. autofunction:: assemblage_properties
.. autofunction:: thermodynamic_property_names

.. autoclass:: PhaseDiagramPropertyGrid
   :members: to_dict, from_dict, solution_at, bind_phases

.. autoclass:: GridSolution
   :members: to_dict

Expressions, branches and contours
----------------------------------

.. autofunction:: phase_composition_grid
.. autofunction:: phase_diagram_property_grid
.. autofunction:: label_phase_diagram_solutions
.. autofunction:: phase_composition_contours

``phase_diagram_grid_contours`` is an alias of ``phase_composition_contours``
for either composition or scalar-property grids.

.. autofunction:: plot_phase_diagram_contours

Paths and modes
---------------

.. autofunction:: calculate_equilibrium_path
.. autofunction:: sample_equilibrium_path
.. autofunction:: plot_mode_box

.. autoclass:: EquilibriumPath
   :members: success, diagnostics, fractions, coordinates

Potential processing and export
-------------------------------

.. autofunction:: calculate_phase_diagram_grid
.. autofunction:: calculate_potential_grid
.. autofunction:: load_potential_grid
.. autofunction:: save_potential_grid
.. autofunction:: infill_potential_grid
.. autofunction:: smooth_potential_grid
.. autofunction:: write_aspect_entropy_pressure_table

.. autoclass:: PotentialGrid
.. autoclass:: PhaseDiagramCalculation
.. autoclass:: PotentialGridCalculation
.. autoclass:: AspectTableExport

Saving and loading diagrams
---------------------------

.. autofunction:: save_phase_diagram
.. autofunction:: load_phase_diagram
