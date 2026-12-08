# Object models

Each object has a folder `<name>/` in `$OBJ_DATA_DIR/models/` (by default this folder), where `<name>` is the
`--object_name` you pass to `pixi run generate` (see the main [README](../../../README.md#objects)).

```
<name>/
├── <name>.ply / .obj / .stl     the mesh in millimeters, centered on its center of mass
├── <name>_backup.<ext>          the original mesh, before alignment and centering
├── <name>_info.yaml             size, mass and symmetries, in meters and kilograms
├── <name>_collision.obj         all convex parts in one file, colored (for viewing)
├── collision_parts/part_<i>.obj convex parts used as collision meshes
└── <name>.urdf                  visual mesh, collision parts and inertia
```

## Add a new object

1. Put the mesh in a new folder as `$OBJ_DATA_DIR/models/<name>/<name>.<ext>`, with `<ext>` = `stl`, `ply` or `obj`.
   Meshes in meters are scaled to millimeters automatically.
2. Run:

   ```bash
   pixi run add_object <name>
   ```

   This script ([utils.py](utils.py)):
   1. aligns the mesh with its principal axes of inertia and moves its center of mass to the origin, so the poses
      are given in this frame. Add `--no-preprocess` to keep the mesh's own frame.
   2. scales it to millimeters if it is in meters,
   3. writes the two other formats,
   4. writes `<name>_info.yaml`. It checks rotations every 30° about x, y and z for symmetries.
   5. splits the mesh into at most 16 convex parts with CoACD and writes `<name>.urdf`.

   You can list several objects: `add_object mug earmuffs`.

3. Check the result: open `<name>.ply` and `<name>_collision.obj` in a mesh viewer (e.g. MeshLab), and
   check the symmetries in `<name>_info.yaml`.

### Notes

- **Running again:** after the first run, the folder has all three formats. Use `--ext` to choose which one is the
  source, e.g. `add_object <name> --ext ply`. The other two formats are overwritten from it.
- **Colors:** a `.stl` has no colors, so the `.ply` and `.obj` made from it have none either. If your mesh has
  colors, start from the `.ply` or `.obj`.
- **Mass and inertia** use a uniform density of 5000 kg/m³. Edit `DENSITY` in [utils.py](utils.py) to change it.
