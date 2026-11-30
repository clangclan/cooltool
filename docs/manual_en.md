# cooltool user manual

cooltool is a **fast 1-D steady-state cooling analysis** tool for regeneratively cooled thrust chambers. It reads a
chamber solid (STEP or STL) and recognises the cooling channels automatically. From the coolant flow and the operating
conditions it computes, along x:

- wall temperatures and heat flux
- coolant temperature and pressure
- margins

A run usually takes a few seconds to a few tens of seconds.

> This is an approximate tool for concept design and trade studies. Verify final design decisions by test or by
> higher-fidelity analysis. Section 5 gives the expected accuracy.

---

## 1. Installation and start

1. Install Python 3.11–3.13 on 64-bit Windows. With the python.org installer, include the "py launcher".
2. Double-click `install.bat`. It creates `.venv` in the same folder and installs the packages (internet needed, once).
   Packages: numpy, scipy, matplotlib, cantera, CoolProp, cascadio, pytest.
3. Double-click `run.bat` to open the GUI.
4. Optional: `run_tests.bat` runs the automated tests to check the installation.

Command line (batch runs):

```
.venv\Scripts\python.exe -m cooltool model.stp --case case.json --out outdir --lang en
.venv\Scripts\python.exe -m cooltool --print-defaults > case.json
```

| Option | What it does |
|---|---|
| `--set key=value` | Overrides one input; repeatable, e.g. `--set mdot_c=0.2 --set OF=1.8` |
| `--axis auto\|x\|y\|z` | Sets the axis of revolution (default: detect) |
| `--N` | Sets the channel count |
| `--x-cool XA XB` | Sets the cooled range [mm] |
| `--rc-throat` | Sets the throat curvature radius [mm] |
| `--dx` | Sets the slice spacing [mm] |
| `--stl-unit` | Sets the STL length unit [mm per unit] |
| `--tol` | Sets the STEP tessellation tolerance [mm] |

The model argument may also be a `geometry.json` saved by the GUI or the CLI.

Exit codes: 0 OK, 2 input or geometry error (message printed), 3 unexpected error.

## 2. Getting started with the example

```
.venv\Scripts\python.exe examples\make_example.py
```

This writes `examples\example_chamber.stl`, a virtual chamber: throat radius 10 mm, 0.8 mm hot wall, 36 helical
channels 0.9 × 1.2 mm.

In the GUI:

1. Open the STL with [Open model].
2. Load `examples\example_case.json` with [Load inputs].
3. Press [Run].

The example is a demonstration geometry, not a working design. A warning that the throat wall exceeds the CuCrZr
allowable temperature is expected.

## 3. GUI workflow

### 3.1 Geometry (tab 1)

**Open model** loads a STEP (.stp/.step) or STL file. Recognition starts automatically.

**Required model**

- One **solid** of the wall material: hot wall, slotted liner and closeout merged into one body. A model of the fluid
  volume (channel cores) is not recognised.
- An axisymmetric chamber: round chamber, then throat, then nozzle.
- Channels must run along the axis with a constant count. Straight or helical channels both work.
- Manifolds, ports and sensor holes may be present. Cavities that are not channels are ignored with a warning.

**Units.** STEP units come from the file header. STL has no units, so enter the mm per STL unit: 1 for a mm model, 25.4
for inches.

**Recognition settings**

| Setting | Default | Notes |
|---|---|---|
| Slice spacing | blank = length/400 | Smaller is more detailed but slower. Up to 600 stations (automatic) or 4000 (given); beyond that the spacing is widened with a warning. |
| STEP tessellation tolerance | 0.01 mm | Use 0.005 for very small channels (width under 0.5 mm). |
| Axis of revolution (model) | detect | The model axis (X/Y/Z) the chamber is revolved about. Detection tries the coordinate and principal directions and keeps the one that gives axisymmetric sections. If detection is wrong or fails, choose the axis yourself. A chosen axis that gives no axisymmetric sections is reported as an error. |
| Flip axis direction | off | The injector end (wide chamber) is detected automatically. Tick this if the detection is wrong. |

**Recognised automatically**

- the rotation axis (best section circularity)
- the hot-gas contour and the cooled range
- per station:
  - channel count N
  - channel area normal to the channel
  - wetted perimeter and hydraulic diameter
  - channel width and height
  - hot-wall thickness, closeout thickness and land width
  - helix angle and channel centre radius
- the throat radius and throat curvature radius

**Screen layout.** The left half of the right-hand area shows the 3-D model and the right half the recognised-geometry
plots. Drag the divider to change the split.

- The model is shown in model coordinates (X/Y/Z) as soon as it is read, even if recognition fails. Use it to see which
  axis the chamber was modelled about and choose the axis.
- After recognition it shows the axis (red, injector → nozzle), the cooled-range ends (blue rings) and the throat
  (orange ring).
- "Half cut-away" removes the half facing you so the inside of the hot wall is visible. The cut follows the view after
  you rotate.
- Drag to rotate, use the wheel to zoom at the cursor, right- (or middle-) drag to pan. [Reset view] returns to the
  start view. The X/Y/Z arrows at the bottom left show the model axes.
- The model is drawn on the GPU (Vulkan) from the whole original mesh at screen resolution, also while rotating or
  zooming. The renderer in use is shown at the top right of the 3-D view.
- Without Vulkan (no driver, wgpu not installed, ...) the CPU renderer is used automatically. It draws a reduced mesh at
  lower resolution while dragging and the full render when you release the mouse.
- Environment variables: `COOLTOOL_RENDER=cpu` always uses the CPU renderer; `COOLTOOL_GPU=intel` (part of a device
  name) selects that GPU (default: discrete GPU first).
- GPU memory: the mesh is uploaded once at about 16 bytes per triangle; 4× or 1× MSAA is chosen so the screen
  buffers stay under 128 MB.

**Working during a job.** Recognition and runs run in a separate worker process, so the window, the 3-D view and the
plots stay usable during a job. [Stop] ends the running job at once (the worker is restarted for the next job).

**Memory.** The worker keeps only the last model in memory. numpy/scipy use one matrix-math thread by default
(`OPENBLAS_NUM_THREADS`): more threads do not speed this program up and only add the memory each thread reserves.

**Progress.** While recognising or running, the status bar shows the current stage and a progress bar. The STEP
conversion time cannot be known in advance, so the bar moves back and forth there; the later stages (axis search,
slicing, channel sections) show a percentage. The run repeats the gas equilibrium and the coolant march in outer
iterations whose number is not known beforehand, so its percentage is an estimate.

**Review / edit.** Always check the recognised geometry in the plots and the warnings.

The plots show:

- the contour and the channel centre radius
- thicknesses, widths, heights and Dh
- the area, with interpolated stations marked by a red x
- the helix angle

You can edit:

| Item | Use |
|---|---|
| Cooled range start/end x | When a manifold was placed wrongly. |
| Channel count | The channel size is kept; the land width follows the new pitch. |
| Throat curvature radius | Used by Bartz. If it is not found, the throat radius is used with a warning. |
| Scales | Hot-wall thickness, land width and channel area. The area scale changes width, height and Dh by √scale. |

After [Apply edits], runs use the edited geometry. [Reset to recognised] restores the recognised values. The edits are
recorded in the geometry file and the result summary.

[Save geometry] stores the recognised geometry as `.json`. [Load geometry] reopens it without reading the STEP again.

### 3.2 Inputs (tab 2)

Inputs outside the allowed range are refused, and the message names the field.

| Field | Unit | Notes |
|---|---|---|
| Coolant | - | IPA (built-in table), or a CoolProp fluid: ethanol, methanol, water, n-dodecane (kerosene surrogate), methane, hydrogen, ammonia, propane |
| Coolant flow | kg/s | total jacket flow |
| Coolant inlet temperature | K | |
| Coolant inlet end | - | nozzle end (counter-flow, usual) or injector end |
| Pressure condition | - | (1) jacket inlet pressure; (2) injector ΔP, so jacket outlet = Pc + ΔP; (3) injector CdA, with ΔP = (ṁ/CdA)²/2ρ |
| Coolant is the fuel | - | If on, all coolant is injected as fuel; if off, enter the fuel flow |
| Fuel / oxidizer | - | Fuels: IPA, ethanol, methanol, RP-1, methane, hydrogen. Oxidizers: LOX, N2O, H2O2 90 %, GOX |
| Oxidizer given as | - | O/F, or oxidizer flow |
| Chamber pressure | - | "from flow": Pc = ṁ·c*·η/A_t, iterated with the regenerative enthalpy gain of the fuel; or given directly |
| c* efficiency | - | 0.5–1.05 |
| Wall material | - | CuCrZr, OFHC copper, GRCop-42, Inconel 718, SS 316L, AlSi10Mg, or custom (constant conductivity) |
| Allowable wall temperature | K | blank = material default |
| Sand-grain roughness ks | µm | Colebrook equivalent sand-grain roughness (not Ra): machined 10–30, AM 30–100 |
| Gas-side h multiplier | - | multiplies both gas-side models; default 1. Use it for film cooling or a conservative check. |
| Extra radiative heat flux | MW/m² | default 0 |
| Frozen expansion | - | default: shifting equilibrium |

All static pressures are **absolute pressure (`bar abs`)**, not gauge pressure (1 bar abs ≈ 0 bar(g)); only ΔP values are pressure differences in bar. [Save inputs] and [Load inputs] keep the inputs as `.json`.

### 3.3 Results (tab 3)

Every run computes the same case with both gas-side models (Bartz and Ambrok, see 4.2) and shows them side by side, so a run takes twice as long.

**Summary**: one column per model. Plots draw Bartz solid and Ambrok dashed. A warning that only one model gives is prefixed with its name.


| Item | Notes |
|---|---|
| Max. hot-wall temperature | with its location |
| Wall temperature margin | allowable − max.; negative means exceeded |
| Max. heat flux, total heat load | |
| Coolant outlet temperature and rise | |
| Jacket inlet/outlet pressure and pressure drop | |
| Chamber pressure | |
| Outlet − chamber pressure | the ΔP available for the injector |
| c*, combustion temperature | |
| Throat area and curvature radius | |
| Max. coolant velocity | |
| Min. boiling margin | saturation temperature − coolant-side wall temperature |
| Max. q/CHF | |
| Converged | |

**Plots**

| Plot | Shows |
|---|---|
| Wall / coolant temperature | hot wall, coolant-side wall, coolant and the allowable |
| Heat flux / heat-transfer coefficients | |
| Coolant pressure / velocity / Re | |
| Margins | wall temperature, boiling, CHF |

**Saving**

- [Save CSV] writes all results along x, one file per model (`name_bartz.csv`, `name_ambrok.csv`), plus a `*_summary.txt`.
- [Save figures] writes every plot as PNG, plus the CSV and summary, into one folder.

When you change the inputs or the geometry, the Results tab shows "Geometry or inputs changed. Run again."

### 3.4 Log (tab 4)

Messages from recognition and solving. Details of unexpected errors are also kept here.

## 4. Models

### 4.1 Geometry recognition

1. The STEP file is tessellated with OpenCascade (cascadio).
2. The mesh is sliced densely normal to the axis.
3. The closed loops in each section are classified:
   - hot wall: the innermost ring around the axis
   - outer boundary
   - manifold rings
   - channel holes: the group of equal holes
4. The helix angle comes from the angular motion of the channels between sections.
5. Axial sections are projected onto the channel direction to get the normal-section values.
6. Stations where channels are interrupted or abnormal are interpolated from neighbours, with a warning.

### 4.2 Hot gas

- Equilibrium combustion at constant pressure (HP) with Cantera (gri30_highT).
- Isentropic nozzle expansion with shifting (or frozen) equilibrium gives static state and properties at each area
  ratio.
- Heat-transfer coefficient: both models are computed. Both use the same σ property correction (ω = 0.6).
  - **Bartz** (default) is a local correlation; it does not know how far the boundary layer has grown.
  - **Ambrok** is the energy-integral form for a turbulent boundary layer growing from the injector face,
    St = 0.0287 Pr^-0.4 r^0.25 μ^0.2 / (∫ r^1.25 G dx)^0.2 (isothermal-wall form). Without any tuning it gives the
    falling heat flux along the cylinder as the boundary layer thickens and the high flux near the injector. The
    expression is singular at the injector face; stations within one wall thickness of it use the value at one wall
    thickness (axial conduction in the wall).
- Acceleration parameter K = ν/u² · du/dx is computed at each station (`K_accel` in the CSV). Above K = 3×10⁻⁶ a
  turbulent boundary layer starts to relaminarize. There, and downstream near the throat, both models can
  over-predict the heat flux (conservative), and a warning is shown. No generally validated correction for this
  exists, so none is applied.
- The adiabatic wall temperature uses recovery factor Pr^(1/3).

### 4.3 Wall

- Radial conduction through a cylindrical wall with temperature-dependent k(T).
- The ribs between channels act as fins with the Lau–Tan lateral Biot correction. When monolithic closeout thickness (`t_close`) is present, the closeout roof acts as a second fin coupled at the rib tip.
- Circumferential (pitch-wise) temperature variation is estimated with 12 Fourier harmonics: `Twg` is the **peak** hot-wall temperature, while heat flux `q` is computed from the pitch-mean hot-wall temperature.
- Implicit 1-D axial wall conduction between stations is coupled with adiabatic ends.

### 4.4 Coolant

The Nusselt number comes from Gnielinski, with these corrections:

- roughness
- entrance effects
- channel curvature: the Dean number raises or lowers h, depending on whether the hot wall is on the outside or the
  inside of the bend
- a wall-layer property factor: a mixing-length solution of the near-wall turbulent layer gives Nusselt and friction
  ratios. These reduce heat transfer and friction for supercritical and hot-wall conditions.

Other parts:

- **Laminar flow:** a developing-flow correlation with rectangular aspect-ratio factors (Shah & London), blended with turbulent between Re 2300 and 4000.
- **Pressure drop:** developing curved laminar friction (Shah + Ito) blended to rough curved Colebrook friction × wall-layer factor, coupled with compressible total-enthalpy acceleration.
- **Near critical pressure:** across `0.94–1.00 Pc`, subcritical and supercritical heat transfer and friction are blended smoothly and a warning is raised.
- **Two-phase states:** the march continues with a warning. Nucleate-boiling enhancement is not credited, so the result
  is conservative.
- **Critical heat flux:** for subcritical liquid (L) stations where the wall reaches saturation, a pool-boiling reference (Zuber + Ivey-Morris subcooling) is reported as `q/CHF` (not a forced-convection burnout certification limit).

### 4.5 Coupling

An outer loop matches chamber pressure, regenerative enthalpy pick-up and jacket pressure. At each station an inner
loop matches the wall temperatures and the wall-layer factors.

## 5. Accuracy and limitations

**Accuracy.** Single-engine benchmark against an internal 3-D solid-conduction solver on the same IPA/CuCrZr geometry array (shared IPA table, Bartz model; illustrative only, not a universal bound for other propellants or geometries).

| Quantity | Difference (same geometry) |
|---|---|
| Peak hot-wall temperature `Twg_max` | −0.1 % (profile RMS ~22 K) |
| Total heat load `Q` | −0.9 % |
| Coolant outlet temperature | −4.7 K |
| Jacket static pressure drop `ΔP` | +22.6 % (+8.9 % with STEP recognition) |
| Chamber pressure `Pc` | −0.4 % |

The table compares runs on the same geometry array (only the ΔP value in parentheses includes STEP recognition). With geometry recognised from a STEP/STL model, the recognition error is added, and the differences in total heat load and coolant outlet temperature can be larger than listed.

**Limitations**

- **Gas side:**
  - The gas-side correlations are uncertain by ±20–30 %; near the throat they can over-predict because of
    relaminarization under strong acceleration. Ambrok assumes a burnt-gas boundary layer from the injector face, so
    it is conservative near the injector.
  - Incomplete combustion near the injector, film cooling and soot are not modelled. Use the gas-side multiplier
    where needed.
- **Scope:**
  - Steady state only; no start transient.
  - Coolant and hot gas are 1-D along the axis. The wall combines radial conduction, pitch-wise Fourier spreading and axial conduction, not a full 3-D conduction solve; channel-to-channel variations are averaged to a representative pitch.
  - The channel count must be constant along the axis. Bifurcating channels are not supported.
- **Coolant properties:**
  - Outside the property range the run stops with a message; nothing is extrapolated.
  - IPA built-in table: 1–70 bar, 280–1500 K.
  - CoolProp fluids: each fluid's own valid range.
- **Near critical pressure** (for example IPA ≈ 47.6 bar) properties change sharply, so uncertainty is larger. A
  warning is shown.

## 6. Warnings and errors

The tool aims never to give a silently wrong answer. If the geometry is doubtful, it refuses to run or warns with the
result.

### 6.1 Geometry warnings

| Warning | Meaning / action |
|---|---|
| Open sections / interpolated stations | The mesh is not watertight or a channel is interrupted. Check the interpolated stations (red x in the plots). |
| Other cavities ignored | Sensor ports and similar. Fine if they are not channels. |
| Helix tracking uncertain / unequal channel areas | Check the helix angle and area plots. |
| Wide land | Uneven channel spacing. The wall behind a wide land is hotter than the 1-D result. |
| No clear throat | Check the axis direction and the cooled range. |

### 6.2 Result warnings

| Warning | Meaning / action |
|---|---|
| Allowable or melting temperature exceeded | Change the geometry, the flow or the material. |
| Two-phase / boiling possible / q/CHF | Raise the jacket pressure (supercritical) or the velocity. |
| Low Re | Laminar or transitional flow; heat transfer drops strongly. |
| Outlet pressure < Pc | The coolant cannot be injected at this condition. |
| Near critical pressure | Larger uncertainty. |
| Outer loop not converged | Check the inputs. |

### 6.3 Errors

Errors stop the run and state the cause. Examples:

- missing file or bad format
- no channels or no axis found
- input out of range
- property range left
- coolant and fuel differ
- coolant pressure at or below zero

## 7. CSV columns

| Columns | Meaning |
|---|---|
| `x_mm`, `r_hot_mm` | position, hot-wall radius |
| `Twg_K`, `Twc_K`, `Tb_K` | hot-wall, coolant-side wall and coolant temperatures |
| `q_MW_m2` | heat flux at the hot wall |
| `hg_W_m2K`, `hc_W_m2K` | gas-side and coolant-side heat-transfer coefficients |
| `Taw_K` | adiabatic wall temperature |
| `P_bar`, `rho_kg_m3`, `vel_m_s`, `Re` | coolant state |
| `eta_fin` | land fin efficiency |
| `F_h_wall_layer` | wall-layer factor |
| `Tsat_margin_K`, `q_over_CHF` | boiling margins |
| `phase_L0_S1_V2_TP3` | coolant phase: 0 liquid, 1 supercritical, 2 vapour, 3 two-phase |
| `Mach_gas`, `p_gas_bar` | hot gas |
| `A_ch_mm2`, `Dh_mm`, `t_wall_mm`, `w_land_mm`, `helix_deg` | geometry used |
| `K_accel` | gas-side acceleration parameter K = ν/u² · du/dx |
