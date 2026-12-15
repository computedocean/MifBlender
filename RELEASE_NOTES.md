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
