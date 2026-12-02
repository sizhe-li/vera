`previous_layout_modules.txt` lists every Python module of the previous package layout
(public commit e9bf1c8). `test_architecture.py` checks that each one still resolves
through `vera.compat`.

`previous_layout.pt` holds outputs of the previous layout on seeded tiny CPU inputs: no
downloaded weights or datasets. It was recorded with `capture_previous_layout.py`
(torch 2.7.1, CPU) against a checkout of e9bf1c8. `test_previous_layout_parity.py` runs
the same inputs through the new modules: Jacobian IDM losses, gradients and one optimizer
step, profiling windows, the Jacobian controller, multiview helpers, WAN sampling and a
direct IDM.
