# Third-party notices

## Music in the listening experiment

[“Enter the Party”](https://incompetech.com/music/royalty-free/index.html?Search=Search&isrc=USUAN1100240) and [“EDM Detection Mode”](https://incompetech.com/music/royalty-free/index.html?Search=Search&isrc=USUAN1500026) by Kevin MacLeod (incompetech.com) are licensed under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). The audio in `benchmarks/listening/master.wav` and `docs/media/taku-listening.mp4` uses excerpts, changes playback speed and pitch, scratches, adjusts levels and mixes the two recordings. Credit the artist, link the license and describe any further changes when sharing the mix. The tracks retain their Creative Commons license. The MIT license applies to the original code and weights.

The [Dyna Taku model in MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/dyna_taku) is copyright (c) 2026 dyna robotics and distributed under [Apache-2.0](https://github.com/google-deepmind/mujoco_menagerie/blob/c78175e250ba36b0c131b8886bdce64eb77bb22a/dyna_taku/LICENSE). Its MJCF, meshes, textures and upstream documentation are fetched separately. The downloader retains the upstream license in `assets/dyna_taku/LICENSE`. See the upstream README for the original model lineage and contact approximations.

The workcell builder modifies a copy of the MJCF in memory. It fixes joints outside the right arm and gripper, changes the resting posture and arm servo gains, enables arm gravity compensation, excludes one adjacent shoulder contact and adds the tabletop, trays, blocks, cameras and lighting. The dashboard screenshot and simulation replay show this modified scene. The asset files on disk remain unchanged.

[MuJoCo](https://github.com/google-deepmind/mujoco) provides the physics engine and renderer. Python dependencies and the FFmpeg executable supplied by imageio-ffmpeg are installed separately under their own licenses. The MIT license in this repository covers original project code and learned parameters. Upstream names and marks belong to their respective owners.

## Workshop assets

The studio uses the following [CC0 assets from Poly Haven](https://polyhaven.com/license).

- [Pliers](https://polyhaven.com/a/pliers) and [Screwdriver](https://polyhaven.com/a/screwdriver) by PierreB3D
- [Combination Wrench](https://polyhaven.com/a/combination_wrench) by BKS
- [Metal Tool Chest](https://polyhaven.com/a/metal_tool_chest) by John Hutcheson and Yann Kervran
- [Wood Table 001](https://polyhaven.com/a/wood_table_001) by Dimitrios Savva and Rico Cilliers

The meshes in `src/taku_live/studio` are static, flattened OBJ conversions of the upstream glTF files, recentered and reoriented for the workbench. The 1K diffuse textures were transcoded to PNG. The chest is a background prop. The working drawer, switch modules, socket deck and test button are original geometry sized for the gripper. Their motion and contact checks are simulated in MuJoCo.
