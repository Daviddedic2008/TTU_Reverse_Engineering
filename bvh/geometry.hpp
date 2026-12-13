// Basic geometry shared by the BVH builder and the BLAS encoder. No TTU format knowledge here.
#pragma once
#include <algorithm>
#include <cfloat>
#include <cstdint>

namespace ttu {

struct vec3 { float x, y, z; };

inline vec3 operator+(vec3 a, vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline vec3 operator-(vec3 a, vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline vec3 operator*(vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline vec3 vmin(vec3 a, vec3 b) { return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)}; }
inline vec3 vmax(vec3 a, vec3 b) { return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)}; }
inline float dot(vec3 a, vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline vec3 cross(vec3 a, vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }

struct Triangle {
    vec3 v[3];
    uint32_t primId;
    // Set by presplitTriangles (presplit.hpp): this reference covers only the part of the triangle
    // inside [clipLo, clipHi]. Builders bound and sort it by that box; the hardware still tests the
    // whole triangle, so splitting changes speed, never results.
    bool clipped = false;
    vec3 clipLo{}, clipHi{};
};

// Axis-aligned box. A default-constructed box is empty (grows to fit the first point).
struct Aabb {
    vec3 lo{FLT_MAX, FLT_MAX, FLT_MAX};
    vec3 hi{-FLT_MAX, -FLT_MAX, -FLT_MAX};

    void grow(vec3 p) { lo = vmin(lo, p); hi = vmax(hi, p); }
    void grow(const Aabb& b) { lo = vmin(lo, b.lo); hi = vmax(hi, b.hi); }
    bool contains(const Aabb& b) const {
        return b.lo.x >= lo.x && b.lo.y >= lo.y && b.lo.z >= lo.z && b.hi.x <= hi.x && b.hi.y <= hi.y && b.hi.z <= hi.z;
    }
    float area() const {  // surface area; 0 for an empty box
        const vec3 d = hi - lo;
        if (d.x < 0 || d.y < 0 || d.z < 0) return 0.0f;
        return 2.0f * (d.x * d.y + d.y * d.z + d.z * d.x);
    }
};

inline Aabb bounds(const Triangle& t) {
    Aabb b;
    if (t.clipped) { b.lo = t.clipLo; b.hi = t.clipHi; return b; }
    for (const vec3& p : t.v) b.grow(p);
    return b;
}

inline vec3 centroid(const Triangle& t) {
    if (t.clipped) return (t.clipLo + t.clipHi) * 0.5f;
    return (t.v[0] + t.v[1] + t.v[2]) * (1.0f / 3.0f);
}

}  // namespace ttu
