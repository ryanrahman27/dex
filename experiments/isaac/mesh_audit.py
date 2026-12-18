"""Optional offline visual-mesh audit. Requires python-fcl, independent of PhysX colliders."""

import itertools

import numpy as np


def adjacent(a, b):
    """Ignore only parent-child joints, including both jaw mounts and shoulder mounts."""
    if b == "torso_body_link":
        return a in ("link0", "left_link0")
    if not b.startswith(("left_link", "link")) or a[:-1] != b[:-1]:
        return False
    return int(a[-1]) == min(int(b[-1]) - 1, 6)


class TriangleAudit:
    def __init__(self, arms, links, surfaces):
        import fcl

        self.links = links
        self.models = {}
        self.bounds = {}
        self.fixed = {}
        self.triangles = 0

        def add(key, arm, body):
            vertices, faces = [], []
            offset = 0
            for v, f in surfaces(arm, body):
                vertices.append(v)
                faces.append(f + offset)
                offset += len(v)
            if not vertices:
                return
            v = np.vstack(vertices)
            f = np.vstack(faces).astype(np.int32)
            model = fcl.BVHModel()
            model.beginModel(len(f), len(v))
            model.addSubModel(v, f)
            model.endModel()
            self.models[key] = model
            self.triangles += len(f)
            self.bounds[key] = np.array(list(itertools.product(*zip(v.min(0), v.max(0)))))

        for i, key in enumerate(links):
            arm = arms[i // 9]
            add(key, arm, arm.links[i % 9])
        for body, position, rotation in arms[0].fixed:
            key = body.get("name")
            add(key, arms[0], body)
            if key in self.models:
                self.fixed[key] = (position, rotation)
        pairs = itertools.chain(
            itertools.combinations(links, 2), itertools.product(links, self.fixed)
        )
        self.pairs = [(a, b) for a, b in pairs if not adjacent(a, b)]

    def check(self, p, r):
        import fcl

        data = {key: (p[:, j], r[:, j]) for j, key in enumerate(self.links)}
        for key, (pos, rot) in self.fixed.items():
            data[key] = np.broadcast_to(pos, (len(p), 3)), np.broadcast_to(rot, (len(p), 3, 3))
        lo, hi = {}, {}
        for key, (pos, rot) in data.items():
            corners = (rot @ self.bounds[key].T).transpose(0, 2, 1) + pos[:, None, :]
            lo[key], hi[key] = corners.min(1), corners.max(1)

        def body(key, i):
            pos, rot = data[key]
            return fcl.CollisionObject(self.models[key], fcl.Transform(rot[i], pos[i]))

        request = fcl.CollisionRequest(num_max_contacts=1)
        count, first = 0, None
        for a, b in self.pairs:
            for i in np.flatnonzero(np.all((lo[a] <= hi[b]) & (lo[b] <= hi[a]), axis=1)):
                if fcl.collide(body(a, i), body(b, i), request, fcl.CollisionResult()):
                    count += 1
                    if first is None or i < first["sample"]:
                        first = {"sample": int(i), "pair": [a, b]}
        return {
            "scope": "Moving links against non-adjacent moving links and fixed robot body at each sample",
            "triangles": self.triangles,
            "pairs": len(self.pairs),
            "intersections": count,
            "first": first,
        }
