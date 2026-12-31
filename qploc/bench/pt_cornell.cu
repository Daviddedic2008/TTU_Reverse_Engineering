#ifdef CUBE_LIGHT  // live demo: samples_per_launch = spp | (accumulation cycle << 8)
#define PT_SPP   ( params.samples_per_launch & 255u )
#define PT_CYCLE ( params.samples_per_launch >> 8 )
#else
#define PT_SPP   params.samples_per_launch
#endif
// Derived from the OptiX 9.1 SDK sample optixPathTracer.cu (NVIDIA, BSD-3). Change: per-triangle
// material in vertices[3*prim].w (0 white, 1 green, 2 red, 3 light, 4 mirror, 5 glass, 6 purple glossy, 7 purple glass), specular-aware emission.
/*
 * SPDX-FileCopyrightText: Copyright (c) 2019 - 2024  NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <optix.h>

#include "optixPathTracer.h"

#include <sutil/cuda/helpers.h>
#include <sutil/cuda/random.h>
#include <sutil/vec_math.h>

extern "C" {
__constant__ Params params;
}

//------------------------------------------------------------------------------
//
// Orthonormal basis helper
//
//------------------------------------------------------------------------------


struct Onb
{
  __forceinline__ __device__ Onb(const float3& normal)
  {
    m_normal = normal;

    if( fabs(m_normal.x) > fabs(m_normal.z) )
    {
      m_binormal.x = -m_normal.y;
      m_binormal.y =  m_normal.x;
      m_binormal.z =  0;
    }
    else
    {
      m_binormal.x =  0;
      m_binormal.y = -m_normal.z;
      m_binormal.z =  m_normal.y;
    }

    m_binormal = normalize(m_binormal);
    m_tangent = cross( m_binormal, m_normal );
  }

  __forceinline__ __device__ void inverse_transform(float3& p) const
  {
    p = p.x*m_tangent + p.y*m_binormal + p.z*m_normal;
  }

  float3 m_tangent;
  float3 m_binormal;
  float3 m_normal;
};


//------------------------------------------------------------------------------
//
// Utility functions
//
//------------------------------------------------------------------------------


static __forceinline__ __device__ RadiancePRD loadClosesthitRadiancePRD()
{
    RadiancePRD prd = {};

    prd.attenuation.x = __uint_as_float( optixGetPayload_0() );
    prd.attenuation.y = __uint_as_float( optixGetPayload_1() );
    prd.attenuation.z = __uint_as_float( optixGetPayload_2() );
    prd.seed  = optixGetPayload_3();
    prd.depth = optixGetPayload_4();
    return prd;
}

static __forceinline__ __device__ RadiancePRD loadMissRadiancePRD()
{
    RadiancePRD prd = {};
    return prd;
}

static __forceinline__ __device__ void storeClosesthitRadiancePRD( RadiancePRD prd )
{
    optixSetPayload_0( __float_as_uint( prd.attenuation.x ) );
    optixSetPayload_1( __float_as_uint( prd.attenuation.y ) );
    optixSetPayload_2( __float_as_uint( prd.attenuation.z ) );

    optixSetPayload_3( prd.seed );
    optixSetPayload_4( prd.depth );

    optixSetPayload_5( __float_as_uint( prd.emitted.x ) );
    optixSetPayload_6( __float_as_uint( prd.emitted.y ) );
    optixSetPayload_7( __float_as_uint( prd.emitted.z ) );

    optixSetPayload_8( __float_as_uint( prd.radiance.x ) );
    optixSetPayload_9( __float_as_uint( prd.radiance.y ) );
    optixSetPayload_10( __float_as_uint( prd.radiance.z ) );

    optixSetPayload_11( __float_as_uint( prd.origin.x ) );
    optixSetPayload_12( __float_as_uint( prd.origin.y ) );
    optixSetPayload_13( __float_as_uint( prd.origin.z ) );

    optixSetPayload_14( __float_as_uint( prd.direction.x ) );
    optixSetPayload_15( __float_as_uint( prd.direction.y ) );
    optixSetPayload_16( __float_as_uint( prd.direction.z ) );

    optixSetPayload_17( prd.done );
}


static __forceinline__ __device__ void storeMissRadiancePRD( RadiancePRD prd )
{
    optixSetPayload_5( __float_as_uint( prd.emitted.x ) );
    optixSetPayload_6( __float_as_uint( prd.emitted.y ) );
    optixSetPayload_7( __float_as_uint( prd.emitted.z ) );

    optixSetPayload_8( __float_as_uint( prd.radiance.x ) );
    optixSetPayload_9( __float_as_uint( prd.radiance.y ) );
    optixSetPayload_10( __float_as_uint( prd.radiance.z ) );

    optixSetPayload_17( prd.done );
}


static __forceinline__ __device__ void cosine_sample_hemisphere(const float u1, const float u2, float3& p)
{
  // Uniformly sample disk.
  const float r   = sqrtf( u1 );
  const float phi = 2.0f*M_PIf * u2;
  p.x = r * cosf( phi );
  p.y = r * sinf( phi );

  // Project up to hemisphere.
  p.z = sqrtf( fmaxf( 0.0f, 1.0f - p.x*p.x - p.y*p.y ) );
}


static __forceinline__ __device__ void traceRadiance(
        OptixTraversableHandle handle,
        float3                 ray_origin,
        float3                 ray_direction,
        float                  tmin,
        float                  tmax,
        RadiancePRD&           prd
        )
{
    unsigned int u0, u1, u2, u3, u4, u5, u6, u7, u8, u9, u10, u11, u12, u13, u14, u15, u16, u17;

    u0 = __float_as_uint( prd.attenuation.x );
    u1 = __float_as_uint( prd.attenuation.y );
    u2 = __float_as_uint( prd.attenuation.z );
    u3 = prd.seed;
    u4 = prd.depth;

    // Note:
    // This demonstrates the usage of the OptiX shader execution reordering
    // (SER) API.  In the case of this computationally simple shading code,
    // there is no real performance benefit.  However, with more complex shaders
    // the potential performance gains offered by reordering are significant.
    optixTraverse(
        PAYLOAD_TYPE_RADIANCE,
        handle,
        ray_origin,
        ray_direction,
        tmin,
        tmax,
        0.0f,                     // rayTime
        OptixVisibilityMask( 1 ),
        OPTIX_RAY_FLAG_NONE,
        0,                        // SBT offset
        RAY_TYPE_COUNT,           // SBT stride
        0,                        // missSBTIndex
        u0, u1, u2, u3, u4, u5, u6, u7, u8, u9, u10, u11, u12, u13, u14, u15, u16, u17 );
    optixReorder(
        // Application specific coherence hints could be passed in here
        );

    optixInvoke( PAYLOAD_TYPE_RADIANCE,
        u0, u1, u2, u3, u4, u5, u6, u7, u8, u9, u10, u11, u12, u13, u14, u15, u16, u17 );

    prd.attenuation = make_float3( __uint_as_float( u0 ), __uint_as_float( u1 ), __uint_as_float( u2 ) );
    prd.seed  = u3;
    prd.depth = u4;

    prd.emitted   = make_float3( __uint_as_float( u5 ), __uint_as_float( u6 ), __uint_as_float( u7 ) );
    prd.radiance  = make_float3( __uint_as_float( u8 ), __uint_as_float( u9 ), __uint_as_float( u10 ) );
    prd.origin    = make_float3( __uint_as_float( u11 ), __uint_as_float( u12 ), __uint_as_float( u13 ) );
    prd.direction = make_float3( __uint_as_float( u14 ), __uint_as_float( u15 ), __uint_as_float( u16 ) );
    prd.done = u17;
}


// Returns true if ray is occluded, else false
static __forceinline__ __device__ bool traceOcclusion(
        OptixTraversableHandle handle,
        float3                 ray_origin,
        float3                 ray_direction,
        float                  tmin,
        float                  tmax
        )
{
    // We are only casting probe rays so no shader invocation is needed
    optixTraverse(
        handle,
        ray_origin,
        ray_direction,
        tmin,
        tmax, 0.0f,                // rayTime
        OptixVisibilityMask( 1 ),
        OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_ANYHIT,
        0,                         // SBT offset
        RAY_TYPE_COUNT,            // SBT stride
        0                          // missSBTIndex
        );
    return optixHitObjectIsHit();
}


//------------------------------------------------------------------------------
//
// Programs
//
//------------------------------------------------------------------------------

extern "C" __global__ void __raygen__rg()
{
    const int    w   = params.width;
    const int    h   = params.height;
    const float3 eye = params.eye;
    const float3 U   = params.U;
    const float3 V   = params.V;
    const float3 W   = params.W;
    const uint3  idx = optixGetLaunchIndex();
    const int    subframe_index = params.subframe_index;

    unsigned int seed = sutil::tea<4>( idx.y*w + idx.x, subframe_index );

    float3 result = make_float3( 0.0f );
    int i = PT_SPP;
    do
    {
        // The center of each pixel is at fraction (0.5,0.5)
        const float2 subpixel_jitter = make_float2( sutil::rnd( seed ), sutil::rnd( seed ) );

        const float2 d = 2.0f * make_float2(
                ( static_cast<float>( idx.x ) + subpixel_jitter.x ) / static_cast<float>( w ),
                ( static_cast<float>( idx.y ) + subpixel_jitter.y ) / static_cast<float>( h )
                ) - 1.0f;
        float3 ray_direction = normalize(d.x*U + d.y*V + W);
        float3 ray_origin    = eye;

        RadiancePRD prd;
        prd.attenuation  = make_float3(1.f);
        prd.seed         = seed;
        prd.depth        = 0;

        for( ;; )
        {
            traceRadiance(
                params.handle,
                ray_origin,
                ray_direction,
                0.01f,  // tmin       // TODO: smarter offset
                1e16f,  // tmax
                prd );

            result += prd.emitted;
            result += prd.radiance * prd.attenuation;

            const float p_ = dot( prd.attenuation, make_float3( 0.30f, 0.59f, 0.11f ) );
#ifdef CUBE_LIGHT
            // survival capped at 0.85: still unbiased (no depth limit), but glass/mirror chains no longer run ~30 bounces
            const float p = fminf( p_, 0.85f );
#else
            const float p = p_;
#endif
            const bool done = prd.done  || sutil::rnd( prd.seed ) > p;
            if( done )
                break;
            prd.attenuation /= p;

            ray_origin    = prd.origin;
            ray_direction = prd.direction;

            ++prd.depth;
        }
    }
    while( --i );

    const uint3    launch_index = optixGetLaunchIndex();
    const unsigned int image_index  = launch_index.y * params.width + launch_index.x;
    float3         accum_color  = result / static_cast<float>( PT_SPP );

#ifdef CUBE_LIGHT
    if( subframe_index % PT_CYCLE != 0 )
#else
    if( subframe_index > 0 )
#endif
    {
#ifdef CUBE_LIGHT
        const float                 a = 1.0f / static_cast<float>( subframe_index % PT_CYCLE + 1 );  // restart every v1.y launches
#else
        const float                 a = 1.0f / static_cast<float>( subframe_index+1 );
#endif
        const float3 accum_color_prev = make_float3( params.accum_buffer[ image_index ]);
        accum_color = lerp( accum_color_prev, accum_color, a );
    }
    params.accum_buffer[ image_index ] = make_float4( accum_color, 1.0f);
    params.frame_buffer[ image_index ] = sutil::make_color ( accum_color );
}


extern "C" __global__ void __miss__radiance()
{
    optixSetPayloadTypes( PAYLOAD_TYPE_RADIANCE );

    MissData* rt_data  = reinterpret_cast<MissData*>( optixGetSbtDataPointer() );
    RadiancePRD prd = loadMissRadiancePRD();

    prd.radiance  = make_float3( rt_data->bg_color );
    prd.emitted   = make_float3( 0.f );
    prd.done      = true;

    storeMissRadiancePRD( prd );
}


extern "C" __global__ void __closesthit__radiance()
{
    optixSetPayloadTypes( PAYLOAD_TYPE_RADIANCE );

    HitGroupData* rt_data = (HitGroupData*)optixGetSbtDataPointer();

    const int    prim_idx        = optixGetPrimitiveIndex();
    const float3 ray_dir         = optixGetWorldRayDirection();
    const int    vert_idx_offset = prim_idx*3;

    const float3 v0   = make_float3( rt_data->vertices[ vert_idx_offset+0 ] );
    const float3 v1   = make_float3( rt_data->vertices[ vert_idx_offset+1 ] );
    const float3 v2   = make_float3( rt_data->vertices[ vert_idx_offset+2 ] );
    const float3 N_0  = normalize( cross( v1-v0, v2-v0 ) );

    const float3 N    = faceforward( N_0, -ray_dir, N_0 );
    const float3 P    = optixGetWorldRayOrigin() + optixGetRayTmax()*ray_dir;

    RadiancePRD prd = loadClosesthitRadiancePRD();

    const int    mat  = (int)rt_data->vertices[ vert_idx_offset ].w;
    const bool   spec = ( prd.depth & 0x10000u ) != 0;  // bit 16 of depth: the last bounce was a mirror
    const unsigned diffuseSeen = prd.depth & 0x20000u;  // bit 17: a diffuse bounce happened (then light via mirrors/glass = caustic, skipped)
    prd.depth &= 0xffffu;
    const bool   seeEmit = prd.depth == 0 || ( spec && !diffuseSeen );
    prd.depth |= diffuseSeen;  // light seen directly or through mirrors (NEE covers the rest)
#ifdef CUBE_LIGHT
    // the cube as seen (directly or in mirrors): its colour scaled to peak 1 so it reads as coloured, not white
    const float3 Le  = params.light.emission;
    const float3 seenE = Le / fmaxf( Le.x, fmaxf( Le.y, Le.z ) );
#else
    const float3 seenE = params.light.emission;
#endif
    prd.emitted = ( mat == 3 && seeEmit ) ? seenE * ( spec ? prd.attenuation : make_float3( 1.0f ) ) : make_float3( 0.0f );
#ifdef CUBE_LIGHT
    if( mat == 3 )  // the bulb: pure emitter, uniformly lit; the path ends here (no shading on its surface)
    {
        prd.radiance = make_float3( 0.0f );
        prd.done     = true;
        storeClosesthitRadiancePRD( prd );
        return;
    }
#endif
    // mat 6, purple glossy: 65% of hits take the diffuse purple base (handled below with the other diffuse
    // materials, light sampling included), 35% the purple-tinted rough mirror. Picking a lobe in proportion
    // to its weight keeps the mixture unbiased.
    const bool glossyBase = mat == 6 && sutil::rnd( prd.seed ) < 0.65f;
    if( mat == 6 && !glossyBase )  // rough mirror: the mirror direction jittered inside a sphere of radius 0.18 (glossy)
    {
        float3 j;
        do { j = make_float3( sutil::rnd( prd.seed ), sutil::rnd( prd.seed ), sutil::rnd( prd.seed ) ) * 2.0f - make_float3( 1.0f ); } while( dot( j, j ) > 1.0f );
        float3 d = normalize( reflect( ray_dir, N ) + 0.18f * j );
        if( dot( d, N ) <= 0.0f ) d = reflect( ray_dir, N );
        prd.direction    = d;
        prd.origin       = P;
        prd.attenuation *= make_float3( 0.62f, 0.40f, 0.85f );  // purple-tinted reflection
        prd.radiance     = make_float3( 0.0f );
        prd.done         = false;
        prd.depth       |= 0x10000u;
        storeClosesthitRadiancePRD( prd );
        return;
    }
    if( mat == 5 || mat == 7 )  // glass (7: purple tint) (n = 1.5): Fresnel-weighted choice of reflection or refraction; needs outward normals
    {
        const bool   entering = dot( ray_dir, N_0 ) < 0.0f;
        const float3 n   = entering ? N_0 : -N_0;
        const float  eta = entering ? 1.0f / 1.5f : 1.5f;
        const float  c   = -dot( ray_dir, n );
        const float  k   = 1.0f - eta * eta * ( 1.0f - c * c );
        const float  F   = k < 0.0f ? 1.0f : 0.04f + 0.96f * powf( 1.0f - ( entering ? c : sqrtf( k ) ), 5.0f );
        prd.direction    = sutil::rnd( prd.seed ) < F ? reflect( ray_dir, n ) : normalize( eta * ray_dir + ( eta * c - sqrtf( fmaxf( k, 0.0f ) ) ) * n );
        prd.origin       = P;
        prd.attenuation *= mat == 7 ? make_float3( 0.86f, 0.62f, 0.96f ) : make_float3( 0.97f, 0.99f, 1.0f );
        prd.radiance     = make_float3( 0.0f );
        prd.done         = false;
        prd.depth       |= 0x10000u;  // specular: light seen through it counts
        storeClosesthitRadiancePRD( prd );
        return;
    }
    if( mat == 4 )
    {
        prd.direction    = reflect( ray_dir, N );
        prd.origin       = P;
        prd.attenuation *= make_float3( 0.95f, 0.93f, 0.88f );
        prd.radiance     = make_float3( 0.0f );
        prd.done         = false;
        prd.depth       |= 0x10000u;
        storeClosesthitRadiancePRD( prd );
        return;
    }
    const float3 diff = mat == 6 ? make_float3( 0.48f, 0.16f, 0.70f ) : mat == 1 ? make_float3( 0.05f, 0.80f, 0.05f ) : mat == 2 ? make_float3( 0.80f, 0.05f, 0.05f ) : make_float3( 0.80f );

    unsigned int seed = prd.seed;
    {
        const float z1 = sutil::rnd(seed);
        const float z2 = sutil::rnd(seed);

        float3 w_in;
        cosine_sample_hemisphere( z1, z2, w_in );
        Onb onb( N );
        onb.inverse_transform( w_in );
        prd.direction = w_in;
        prd.origin    = P;

        prd.attenuation *= diff;
        prd.depth       |= 0x20000u;
    }

    const float z1 = sutil::rnd(seed);
    const float z2 = sutil::rnd(seed);
    prd.seed = seed;

    ParallelogramLight light = params.light;
#if defined( CUBE_LIGHT ) && !defined( TOP_LIGHT )
    // sphere light: centre = light.corner, radius = light.v1.x. Sample a direction uniformly in the cone
    // the sphere subtends; for a Lambertian surface the estimate is Le * cos * 2(1 - cosMax).
    {
        const float  r   = params.light.v1.x;
        const float3 cP  = params.light.corner - P;
        const float  d2  = dot( cP, cP );
        float weight = 0.0f;
        if( d2 > r * r )
        {
            const float  cosMax = sqrtf( fmaxf( 0.0f, 1.0f - r * r / d2 ) );
            const float  cosT   = 1.0f - z1 * ( 1.0f - cosMax );
            const float  sinT   = sqrtf( fmaxf( 0.0f, 1.0f - cosT * cosT ) );
            const float  phi    = 2.0f * M_PIf * z2;
            float3 L = make_float3( cosf( phi ) * sinT, sinf( phi ) * sinT, cosT );
            Onb onb( cP / sqrtf( d2 ) );
            onb.inverse_transform( L );
            const float nDl = dot( N, L );
            if( nDl > 0.0f )
            {
                const float b = dot( L, cP ), disc = fmaxf( 0.0f, b * b - d2 + r * r );
                const float tHit = b - sqrtf( disc );  // distance to the sphere's near surface
                if( !traceOcclusion( params.handle, P, L, 0.01f, tHit - 0.01f ) )
                    weight = nDl * 2.0f * ( 1.0f - cosMax );
            }
        }
        prd.radiance = params.light.emission * weight;
    }
#else
    const float3 light_pos = light.corner + light.v1 * z1 + light.v2 * z2;

    // Calculate properties of light sample (for area based pdf)
    const float  Ldist = length(light_pos - P );
    const float3 L     = normalize(light_pos - P );
    const float  nDl   = dot( N, L );
    const float  LnDl  = -dot( light.normal, L );

    float weight = 0.0f;
    if( nDl > 0.0f && LnDl > 0.0f )
    {
        const bool occluded =
            traceOcclusion(
            params.handle,
            P,
            L,
            0.01f,           // tmin
            Ldist - 0.01f);  // tmax

        if( !occluded )
        {
            const float A = length(cross(light.v1, light.v2));
            weight = nDl * LnDl * A / (M_PIf * Ldist * Ldist);
        }
    }

    prd.radiance = light.emission * weight;
#endif
    prd.done     = false;

    storeClosesthitRadiancePRD( prd );
}
