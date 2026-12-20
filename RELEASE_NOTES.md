MifBlender 1.5.7.

759 tools, tested on Blender 3.6.23, 4.2.17, 4.4.0, 5.0.1, 5.2.1 and 5.3.0 on Windows: the same 582 test suites on each,
580 passing and 2 skipped on purpose. A smaller update: fixes from what people ran into with 1.5.6, three new ways to fit
one part to another, and new tree shapes.

New:

- **Grading against a drawing in centimetres.** `bl_compare_to_reference` takes the camera the image was rendered
  through and answers each side of the outline, and the distances between the two outlines, in scene units and cm, so
  "within 1 cm of the reference" needs no conversion by hand. It works out the scale from an orthographic camera, or
  from a perspective camera's lens and the subject's distance, and refuses a picture whose pixels have no fixed length.
- **Smoothing along a band.** `bl_smooth_vertices` with `along` averages each vertex only with its neighbours on the
  edge loop that runs in a plane, so a wave along a band goes and the band's profile across it stays. `keep_boundary`
  `'group'` holds the edge of the chosen region on a closed mesh too.
- **A strip onto an edge loop.** `bl_snap_to_surface` mode `LOOP` moves a strip, such as a piping or a trim, onto an
  edge loop of another mesh or the same one, each cross-section whole and unturned, at the strip's own spacing, and
  reads back the largest gap.
- **Trees.** `bl_build_tree` takes `branch_length` and `crown_base`, for a stem of short side shoots, bare low down -
  a cane, a reed, a whip - instead of a crown.
- **Comparing with a drawing.** `bl_compare_to_reference` scores regions across framings, so one box finds the same
  body part on a render and a painted sheet, and reports the colour inside the outline: a strap one band too low or a
  panel too dark no longer passes on a matching outline. A transparent reference keeps its alpha.

Fixed:

- **Parts judged together.** `bl_mesh_quality` with several objects and `gameReady` judges the parts together too: a
  part that goes through another, or that nothing holds up, fails the assembly. `bl_audit_placement` tests the real
  triangles of every pair whose boxes meet.
- **Edit Mode.** A refusal because an object is in Edit Mode names the call that leaves it. Mesh statistics, quality,
  vertex groups and the Roblox check read a mesh in Edit Mode with its open edits, and leave it there.
- **The book from a checkout.** `bl_book` finds the book in a source checkout too, and a missing Blender is named by
  its port instead of "no Blender answered".
- **Rendering without a graphics driver.** An EEVEE or Workbench render on a computer with no graphics driver no longer
  ends Blender: it renders with Cycles on the CPU and says why.
- **Slow calls say so.** Library scans stop after a time limit and say where to go on; a bake that would run on the CPU
  although a faster device is there says so, with the argument that uses it.
- **Builders.** Every typed builder's output passes the game-ready check over its kinds and seeds: no more corners
  folded through themselves on props, railings, barriers and rocks.
- **Plainer arguments.** Node links take a socket's name, and shading units take "degrees" and "radians".
- **`run_python`** names the cause and the fix when the add-on is registered but not enabled.

The full list is in CHANGELOG.md.
