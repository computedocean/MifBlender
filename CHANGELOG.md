# MifBlender changelog

Every release's notes, newest first, as each was published.

## 1.5.7 (2026-12-20)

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

## 1.5.6 (2026-12-15)

MifBlender 1.5.6.

759 tools, tested on Blender 3.6.23, 4.2.17, 4.4.0, 5.0.1, 5.2.1 and 5.3.0 on Windows: in a full run, 571 test suites
passed on each. After four small fixes, all of them passed again on 5.3.0, and the 36 suites those fixes reach passed
again on the other five. After a last round of fixes to worn metal, colours and mesh replacement, the 31 suites chosen to
cover them passed on all six.
The largest update so far: 18 new tools and several hundred fixes and improvements.

New tools:

- **Start and find:** `bl_new_file` starts a clean file without restarting Blender. `bl_material_users` lists every object
  on a material, and `bl_objects_in_box` lists what is inside a box in the world. `bl_set_image_path` points images at
  other files.
- **Modeling:** `bl_hard_surface_detail` adds radial fins, panel grooves and a bevelled finish in one call.
  `bl_build_armor_plate` builds a curved plate over a limb, `bl_loft_strip_on_surface` a strip that follows a surface, and
  `bl_retopo_regions` a quad-led retopology that keeps region borders.
- **Materials:** `bl_bake_worn_metal` bakes a worn-metal material in one call: paint chipped to bare steel, sized
  to the part, on the GPU when Blender has one enabled. `bl_regions_from_texture` splits a mesh
  into material regions by the colours of its texture.
- **Matching a drawing:** `bl_reference_sheet` crops a turnaround sheet into lined-up views with matching cameras, and
  `bl_clay_gate_sheet` renders clay beside each view on one dated sheet.
- **Checking:** `bl_camera_clearance` finds where a camera path comes too close, `bl_join_step` measures the step where two
  surfaces meet, and `bl_anim_style_report` measures an animation's timing, holds and arcs.
- **Roblox and collision:** `bl_roblox_fit_cage` fits a layered-clothing cage over a garment, `bl_top_coverage` shows where
  it leaves a body open, and `bl_collision_cap` makes one closed collision solid under a surface made of many parts.

Also new:

- **Linux, early.** Setup looks for Blender from packages, Snap, Steam, a tarball and Flatpak. That search has been
  tested with simulated installs only. Given the path to Blender 5.2.5, setup, the background mode and a small render pass on
  GitHub's Ubuntu machines. Please report what you find.
- **`mifblender-mcp serve-headless`** runs the add-on in a background Blender, for a server or an automated job.
- **Ready for MCP SDK 2.x.** The server runs on mcp 1.x and 2.x; the package itself still installs 1.x.
- **Optional quality presets** for lighting, layered surfaces, texture baking and edge bevels. Nothing changes unless you
  ask for one.
- **Kits:** roofs and gable ends, glazed window walls, knee rails, and roads with several junctions.
- **Batches:** a dry run previews every row, and a preview can be committed on its own.
- **Shorter replies** from common tools, with the full record on request. `find_tools` pages through every tool and
  understands both British and American spellings. A wrong tool name is answered with the nearest real tools.

Fixed:

- **Saving.** Saving the open file is always a plain save, a save that wrote nothing is refused instead of reported as
  done, and an undo after a save counts as unsaved work.
- **Long bakes and renders** no longer time out at 150 seconds in a Blender with a window, and a script that never ends is
  stopped after 10 minutes unless you set another limit.
- **Retries.** A write that timed out and is asked again does not run twice.
- **Roblox and FBX exports** read their result back: colours, animation takes, textures and unit scale.
- **Colours with an alpha** are read by the material, kit, nature and rig tools that ask for three numbers, and the reply
  says the alpha was dropped.
- **Baking** refuses UV islands that overlap, keeps a baked material through a save and says when a map came out black.
- **Security.** Repeated wrong tokens are slowed down, and setup no longer writes the Blender token into an AI app's
  config when the token file already holds it.

## 1.5.5 (2026-12-11)

MifBlender 1.5.5.

741 tools, tested on Blender 3.6.23, 4.2.17, 4.4.0, 5.0.1, 5.2.1 and 5.3.0 on Windows.

New in this release:

- **`find_tools` with no keyword lists what there is.** An empty keyword, `"*"` or `"packs"` answers one line per tool
  pack (its id, how many tools it has, its title) and the total, in about 2,000 characters. A bare `"blender"` answers
  the Blender packs, and `"pack:<id>"` lists one pack's tool names. Before, an empty keyword was refused, so there was
  no way to see what the server has without guessing a word.
- **Faster calls to a Blender with a window.** The add-on looks for work every 5 ms instead of every 50 ms, so a call
  starts about 25 ms sooner on average; an idle Blender still uses under 0.1 % of one core.
- **Faster on big meshes.** `bl_create_collision_hull` and `bl_collision_hull_check` use numpy for the hull test (an
  8,000-vertex sphere's hull went from 119 s to 4.3 s), and the UV checks in `bl_mesh_quality` and `bl_uv_info` are about
  five times faster on a 130,000-vertex mesh. A large `bl_create_mesh` call is serialised once instead of twice.
- **The skills say to batch.** The per-area skills and `use-mifblender` tell the assistant to send steps that do not
  wait on each other as one `bl_batch`: one round trip and one undo step.

Fixed:

- **A `run_python` that fails inside `bl_batch` is reported as failed.** It was marked applied and the batch ran on, so
  a client reading the rows saw success. The row now carries the error, the batch stops there unless `continueOnError`,
  and the batch answers with an `error`.
- **`bl_anim_insert_keys_bulk` takes `data_path` in its key rows.** A row spelled `data_path` instead of `dataPath`
  was refused with "keys: Field required", which reads as if the whole list were missing. Through `mif_call` a
  snake_case row key is now mapped to the declared name and the answer says so in `argsRenamed`; a row that really
  lacks a field is refused naming the field and its row, such as `keys[0].dataPath`.
- **The setup command names this release.** The 1.5.4 skill and README told you to run
  `uvx mifblender-mcp==1.5.3 setup`, the release before. They name the version they ship in now.
- **The README's images and licence link work on PyPI.** They were relative links, which PyPI resolves against its own
  pages.
- **Three tools keep to the write roots.** `bl_compose_maps` (`outFolder`), `bl_collect_vdb_frames` (`destination`) and
  `bl_open_for_review` (`capture`) now refuse a folder outside the places MifBlender may write, like every other tool
  that writes a file.
- **`bl_open_for_review` opens the file with its scripts off**, like `bl_open_file` and `bl_file_diff`: a .blend's own
  text blocks and Python drivers do not run, whatever Blender's Auto Run preference says.
- **The release checks read what is published.** The publish workflow now refuses a tag whose files differ from the
  build's manifest, whose versions disagree, or whose README links a relative path.

## 1.5.4 (2026-12-09)

MifBlender 1.5.4.

741 tools (1.5.3 had 737), tested on Blender 3.6.23, 4.2.17, 4.4.0, 5.0.1, 5.2.1 and 5.3.0 on Windows.

New in this release:

- **The assistant reads the book without asking.** `bl_book` searches the Blender book that ships in the add-on
  (`MifBlender/book/`) and returns the few sections that best match a topic, with chapter, section and line. It is local
  and plain: no network, no embeddings. The assistant is told to call it before the first step of a kind of work new to
  the session (modelling, materials and baking, rigging, animation, lighting, geometry nodes, physics, rendering,
  export). Turn it off with the add-on preference *Use the book* or `MIF_BOOK=off`; with no Blender running it searches
  the copy inside the package.
- **Seven per-area skills.** The Claude Code plugin and the PyPI package carry one skill per kind of work (modeling,
  materials and baking, rigging, animation, lighting and rendering, physics, export and hand-off), each with that
  area's tools, the verification rules and the book chapter to read first. The plugin also carries the book's chapters.
  Any other MCP client reads the same text with `mif_help('blender-modeling')`.
- **`bl_pick_pixel`: which object, face and material a camera sees at a pixel.** It also gives the world point, the
  normal and the distance, and honours lens shift, sensor fit and orthographic cameras.
- **The collapsed viewport strip can be opened.** After the idle time the HUD shrinks to a one-line strip; clicking it now
  opens the HUD, the sidebar tab has an Expand HUD button, and the strip says "click to open".
- **More tools and options from use.** `bl_set_object_mode`; `bl_ray_cast` visibility from a camera to targets;
  `bl_clean_mesh` loose face islands and duplicate faces; `bl_fill_mesh_loop` mode `CENTER`; `bl_decimate_mesh` symmetry
  and non-manifold counts; `bl_compose_maps` format and quality; `bl_batch_rename` from the object's name; `bl_batch`
  from a file; self-intersection counts in `bl_mesh_quality`; `list_objects` render visibility; shadow-terminator offsets;
  and a game-ready verdict at the end of every mesh-building reply.
- **The README says what is known on each system.** Windows is tested on Blender 3.6 to 5.3, macOS was tested by a
  contributor, and Linux has been run headless by a user; official Linux support comes next release.

Fixed:

- **A bake into a just-excluded collection is refused again.** The check trusted a lazily rebuilt object list.
- **`create_force_field` and similar ops** no longer fail with "ViewLayer.update() returned a result with an exception
  set" on Blender before 5.0.
- **The game-ready verdict a build op already gave is kept**, with its budget and pass flag, instead of being replaced.
- **`save_file` to the session's own path** saves the session instead of answering `copy` true.
- **`export_mesh` with `bakeAnim`** no longer answers ok over a rig with no animation; the reply reads the curves back
  from the written file. A viewport-hidden mesh is refused before anything is written.
- **`bl_set_render_settings`** reports the exposure it wrote; **`bl_render_still`** reads a pixel region against the
  resolution it renders at, and its clay-with-wire view draws a wire on every mesh in the frame.
- **Smooth modifiers** say when they moved no vertex, and `bl_smooth_vertices` `laplacian` uses its own pass.
- **`set_curve` `fillMode`** is checked against the curve's own dimensions, so a 2D outline can be filled.
- **`bl_assign_action`** warns when NLA strips still drive channels the action does not key, and can isolate them.
- **`bl_warp_to_reference`** takes views whose pictures have different aspects.
- **`bl_objects_overlap`** says when ray parity has no answer for an open mesh.
- **A transport error says whether Blender died**, and a headless Blender answers `ping` and `request_status` while an
  operation runs.
- **`request_status`** takes `requestId` as well as `request_id`; `bl_duplicate_object` takes `object`.

## 1.5.3 (2026-12-07)

MifBlender 1.5.3.

737 tools (1.5.2 had 735), tested on Blender 3.6.23, 4.2.17, 4.4.0, 5.0.1, 5.2.1 and 5.3.0 on Windows.

New in this release:

- **The Blender book comes with the add-on.** The add-on's folder now holds the book as plain Markdown at
  `MifBlender/book/`; start at `book/README.md`. Your assistant can read it offline, with no download.
- **Move a mesh to match a drawing.** `bl_warp_to_reference` moves a mesh so marked points land where a reference
  picture puts them: a vertex, a vertex group, a 3D point or a mark on a solved view, pulled to a pixel in one view,
  pixels in two views, or a 3D point. It reports each point's error before and after, in pixels and in millimetres,
  and how far vertices outside the falloff moved. `dryRun` shows the result without changing the mesh.
- **Where do points land in a camera's image?** `bl_camera_project_points` gives the frame position, the pixel and the
  depth of world points, says whether each is in frame, and names the first object standing in the way. It is read-only.
- **A gallery.** The repository README now has a gallery page with the game-ready remakes, shaded and as wireframe.

Fixed:

- **Camera solving stays inside its window.** `bl_solve_camera_from_reference` kept searching past the
  `searchDegrees` window you gave it, so the answer could land outside the range you asked for. It now stays inside
  the window.
- **Setup picks the right Blender.** A Blender version such as 5.2.2 was read as three separate numbers, and the add-on
  could be installed into Blender 5.0 twice. Versions are now read as versions.
- **A readable warning in the panel.** The line that says another Blender MCP is running was cut in the middle at
  sidebar width; it is now short enough to read whole and says which of the two cases it found.
- **`describe_endpoint` answers for Blender names.** Asking it about a `bl_` tool or a bare add-on op now reaches the
  Blender description instead of an Unreal lookup.

## 1.5.2 (2026-12-05)

MifBlender 1.5.2.

735 tools (1.5.1 had 724), tested on Blender 3.6.23, 4.2.17, 4.4.0, 5.0.1, 5.2.1 and 5.3.0 on Windows.

New in this release:

- **Check a render before it runs.** `bl_render_preflight` looks at a scene for every way a render can run and come
  out wrong without saying so: the camera, the output folder, the compositor switches, the passes the compositor reads,
  missing images and the render device. It changes nothing.
- **Compositor recipes.** `bl_compositor_recipe` puts a named chain on the scene compositor - denoise, glare, a grade
  with a 1D LUT, lens distortion, a file output, or several in order - switches the compositor on, and renders one
  small frame with and without the chain so you can see that it changed the picture.
- **Where two meshes cross.** `bl_mesh_crossing_report` gives the intersection of two meshes as loops of points, each
  with its length and how deep it goes. Instances count as geometry.
- **Rigging and skinning.** `bl_weights_smooth` smooths a skin's weights along its edges and normalises them;
  `bl_limit_weights` keeps each bone's weights inside a capsule round the bone; `bl_rig_deform_test` takes a sweep
  that turns each bone through a range of angles and measures what the mesh does.
- **Multires.** `bl_multires_manage` adds levels, applies the base, reshapes from another mesh or rebuilds lower
  levels from a dense one, and reports the levels and the largest displacement before and after.
- **Moving parts for 3D printing.** `bl_print_motion` sweeps hinges and slides through their range and reports the
  first collision and the gap at each step against the fit, without moving anything.
- **Cloth hems.** `bl_hem_fold_report` measures a garment's hem: folds per metre, how far they go in and out, and
  whether it reads as cloth, flat, crumpled or banded.
- **Faces.** `bl_fill_eye_well` brings the skin between an eye and its socket rim forward to the face.
- **Review marks.** `bl_map_review_marks` reads coloured marks a reviewer drew on a render and says which objects,
  materials and vertex groups they cover.
- **Error reports you keep.** `bl_error_report` writes an anonymised report of failed calls to a local file; nothing
  is sent anywhere.
- **Writes read themselves back.** Tools that change the scene answer `readBack`: what they read again from Blender
  after the change, so a write that did not take shows up in the reply.

Fixed:

- **Glare on Blender 4.4.** The compositor's glare threshold now reaches the setting Blender 4.4 actually uses; before,
  a glare could be built and change nothing in the frame.
- **A GPU render that would fall back to the CPU says so.** When the scene asks Cycles for the GPU and no GPU device
  is enabled, the render is refused with the reason and the backends that do have a device, instead of rendering
  slowly on the CPU without a word. `allowCpuFallback` lets it render on the CPU anyway, and tells you.
- **Overlap checks name a lamp or camera first.** `bl_objects_overlap` and the crossing report refuse an object with
  no surface before they evaluate the scene.

The book: Building Games With AI Agents: The MifBridge Field Manual is free (CC BY-NC-ND 4.0) and covers MifBlender:
https://github.com/mifsopo1/MifBridge-Field-Manual/releases/latest

## 1.5.1 (2026-11-30)

MifBlender 1.5.1.

724 tools (1.5.0 had 469), tested on Blender 3.6.23, 4.2.17, 4.4.0, 5.0.1, 5.2.1 and 5.3.0 on Windows.

New in this release:

- **3D printing.** Check a model and get it ready for a printer, in millimetres: whether it will slice, wall
  thickness, overhangs, the best way up, real size, hollow shells, splitting into parts with dowel pins, mounts and
  openings, and a 3MF or STL file.
- **Print fits by name.** Dowel pins, seams and hinges take a fit - press, slide or loose - instead of a clearance in
  millimetres.
- **Roads.** `bl_build_road` lays a race road along a curve, and `bl_road_report` measures it.
- **Render on another PC.** `bl_render_seats` checks the render machines you list, and `bl_render_offload` renders an
  animation's frames on them and brings the frames back.
- **Many more tools** for modelling, mesh editing, UVs, materials, rigging, animation, curves, geometry nodes, sculpting,
  scenes, files and video.
- **Blender 5.3 support.** The supported range is now Blender 3.6 to 5.3.
- **macOS support: process memory and child-process tracking via the system library, and Blender.app resolved for
  review windows - contributed by Hudsoonvid.** The memory limits on background jobs and simulations now work on a
  Mac, and `bl_open_for_review` accepts Blender.app. Setup also finds a Blender installed through Steam,
  `--blender` takes a Blender.app, and on a Mac the server finds a Homebrew ffmpeg for GIF and WebP previews. On Linux
  and macOS a child process left open for you now starts in a session of its own, so a Ctrl+C in the terminal that
  started Blender does not end it.
  macOS: tested by the contributor on Apple Silicon with Blender 5.3; not tested by us.
  On a Mac: install uv (`brew install uv`), quit Blender, then run `uvx mifblender-mcp setup` in Terminal.

Fixed:

- **bl_import_mesh no longer clears the scene unless clear_scene is true.** Reading back an exported file used to delete
  everything else in the scene.
- **A baked material glows like its source.** A material built from an emission bake kept an Emission Strength of 0.
- **A DIFFUSE color bake warns that it is not the albedo**, and names BASE_COLOR, the pass for an albedo map.
- **Weathering preset "stylized"**: edge wear with no grime and no color variation, for flat stylized colors.
- **Checking on a bake no longer fills the undo history.**
- **No more false "server out of date" warning** from bl_status, and a call that timed out can be looked up with
  `bl_request_status`.

The book: Building Games With AI Agents: The MifBridge Field Manual is free (CC BY-NC-ND 4.0) and covers MifBlender.
Its update 2, for MifBlender 1.5.1, lands with this release:
https://github.com/mifsopo1/MifBridge-Field-Manual/releases/latest

Known issue on Blender 5.3.0: in our test runs, one long Blender session running every MifBlender operation in turn
crashed Blender inside its own rigid-body code when the frame changed. Each operation passed on its own, MifBlender's
suites pass on 5.3.0, and 1.5.0 does the same. It is being looked into.

The add-on zip is attached below as `MifBlender-1.5.1.zip`. To install or upgrade with uv: `uvx mifblender-mcp setup`
(or `--upgrade`).

## 1.5.0 (2026-11-27)

MifBlender 1.5.0.

469 tools (1.4.0 had 437), tested on Blender 3.6.23, 4.2.17, 4.4.0, 5.0.1 and 5.2.1 on Windows.

New in this release:

- **Undo and redo as tools.** `bl_undo`, `bl_redo` and `bl_undo_history`: every call that changes the scene is one
  Blender undo step, and the answer says what the scene gained and lost.
- **Kit pieces.** `bl_build_stairs`, `bl_build_railing`, `bl_build_sign` and `bl_build_decal`, with `bl_kit_audit` and
  `bl_kit_preview` to check a set of pieces together.
- **Checking a model.** `bl_ray_cast`, `bl_vertex_info`, `bl_silhouette_stats`, `bl_self_clipping`, `bl_pose_seams`,
  `bl_render_pixel_probe` and `bl_look_studio` for a neutral studio look at the result.
- **Modelling and UVs.** `bl_sdf_union`, `bl_split_plates`, `bl_conform_sheet`, `bl_cell_pattern`, `bl_uv_to_cell`,
  `bl_unwrap_organic`, `bl_export_mirrored_side`, `bl_compose_maps`, `bl_normal_map_convention` and
  `bl_bake_modifier_texture`.
- **Roblox checks for a model made in Blender.** `bl_roblox_preflight`, `bl_roblox_ugc_check`, `bl_roblox_kit_check`,
  `bl_roblox_fit_check`, `bl_roblox_pbr_bake`, `bl_roblox_bone_clip` and `bl_roblox_action_samples`.
- **Scenes and view layers.** `bl_set_current_scene`, `bl_delete_scene`, `bl_list_view_layers`, `bl_link_objects` and
  `bl_unlink_objects`.
- **Finding tools.** `bl_describe_op` describes any op's parameters before a call; `mif_help`, `mif_list_packs` and
  `mif_enable_pack` show and load the tool packs.
- Many fixes to existing tools, each read back after it runs: among them duplicate_object keeping its rotation and scale
  in a collection hidden in the viewport.

The add-on zip is attached below as `MifBlender-1.5.0.zip`. To install or upgrade with uv: `uvx mifblender-mcp setup`
(or `--upgrade`).

## 1.4.0 (2026-11-18)

MifBlender 1.4.0.

## 1.3.1 (2026-11-09)

MifBlender 1.3.1.
