#include "Common.h"

// Cook-Torrance PBR with IBL approximation
inline float DistributionGGX(float3 N, float3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / (PI * denom * denom);
}

inline float GeometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / (NdotV * (1.0 - k) + k);
}

inline float GeometrySmith(float3 N, float3 V, float3 L, float roughness) {
    return GeometrySchlickGGX(max(dot(N, V), 0.0), roughness) *
           GeometrySchlickGGX(max(dot(N, L), 0.0), roughness);
}

inline float3 fresnelSchlick(float cosTheta, float3 F0) {
    return F0 + (1.0 - F0) * pow(1.0 - cosTheta, 5.0);
}

inline float3 envBRDFApprox(float3 albedo, float metallic, float roughness, float NdotV) {
    float3 F0 = mix(float3(0.04), albedo, metallic);
    float2 envBRDF = float2(1.0 - roughness, pow(1.0 - NdotV, 5.0)) * (1.0 - roughness);
    return F0 * envBRDF.x + envBRDF.y;
}

struct LightingOut {
    float4 color [[color(0)]];
};

fragment LightingOut lighting_fragment(
    float4 position [[position]],
    constant FrameUniforms& frame [[buffer(0)]],
    texture2d<float> gAlbedoMetallic [[texture(0)]],
    texture2d<float> gNormalRoughness [[texture(1)]],
    texture2d<float> gEmissiveAO [[texture(2)]],
    texture2d<float> gDepth [[texture(3)]],
    texture2d<float> gtaoTex [[texture(4)]],
    texture2d<float> ssrTex [[texture(5)]],
    depth2d<float> shadowDepth [[texture(6)]],
    sampler s [[sampler(0)]],
    sampler shadowCompareSampler [[sampler(1)]]
) {
    float2 uv = position.xy / frame.screenSize;
    float depth = gDepth.sample(s, uv).r;
    if (depth >= 1.0) {
        float3 skyTop = float3(0.35, 0.48, 0.72);
        float3 skyBot = float3(0.62, 0.66, 0.72);
        float t = uv.y;
        return LightingOut{ float4(mix(skyBot, skyTop, t), 1.0) };
    }

    float4 albedoMet = gAlbedoMetallic.sample(s, uv);
    float4 normRough = gNormalRoughness.sample(s, uv);
    float4 emissiveAO = gEmissiveAO.sample(s, uv);

    float3 albedo = albedoMet.rgb;
    float metallic = albedoMet.a;
    float3 N = normalize(normRough.rgb * 2.0 - 1.0);
    float roughness = normRough.a;
    float ao = emissiveAO.a;
    float3 emissive = emissiveAO.rgb;

    // depth 来自抖动投影，必须用匹配的逆矩阵重建世界坐标
    float3 worldPos = reconstructWorldPos(uv, depth, frame.invViewProjMatrix);
    float3 V = normalize(frame.cameraPos - worldPos);

    float3 Lsun = normalize(frame.lightDir.xyz);
    float3 L2 = normalize(float3(-0.8, 0.4, -0.5));
    float3 L3 = normalize(float3(0.0, 0.2, -1.0));

    float3 F0 = mix(float3(0.04), albedo, metallic);
    float3 Lo = float3(0.0);

    float shadow = frame.enableShadows
        ? sampleShadowMap(worldPos, N, shadowDepth, shadowCompareSampler, frame)
        : 1.0;

    float3 lights[3] = { Lsun, L2, L3 };
    float3 lightColors[3] = { float3(1.0, 0.98, 0.95), float3(0.55, 0.62, 0.78), float3(0.35, 0.42, 0.58) };
    float lightInts[3] = { 5.0, 1.4, 0.7 };
    float lightShadow[3] = { shadow, 1.0, 1.0 };

    for (int i = 0; i < 3; i++) {
        float3 L = lights[i];
        float3 H = normalize(V + L);
        float NdotL = max(dot(N, L), 0.0);
        float NdotV = max(dot(N, V), 0.0);

        float D = DistributionGGX(N, H, roughness);
        float G = GeometrySmith(N, V, L, roughness);
        float3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);

        float3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 0.001);
        float3 kD = (1.0 - F) * (1.0 - metallic);
        Lo += (kD * albedo / PI + spec) * lightColors[i] * lightInts[i] * NdotL * lightShadow[i];
    }

    float NdotV = max(dot(N, V), 0.0);
    float3 ibl = envBRDFApprox(albedo, metallic, roughness, NdotV);
    float4 gtaoData = frame.enableGTAO ? gtaoTex.sample(s, uv)
                                       : float4(N * 0.5 + 0.5, 1.0);
    float3 bentNormal = normalize(gtaoData.rgb * 2.0 - 1.0);
    float skyVisibility = pow(gtaoData.a, 0.82);

    float skyT = saturate(bentNormal.y * 0.5 + 0.5);
    float3 skyColor = mix(float3(0.18, 0.20, 0.24),
                          float3(0.42, 0.55, 0.78), skyT);
    float horizonWarmth = pow(1.0 - abs(bentNormal.y), 3.0);
    skyColor += float3(0.10, 0.075, 0.045) * horizonWarmth;
    float3 diffuseSky = skyColor * albedo * (1.0 - metallic) * (1.0 / PI);
    float3 specularSky = skyColor * ibl;
    float3 ambient = (diffuseSky + specularSky) * skyVisibility * ao;

    // AO 只描述环境半球可见性；太阳直射仅由 Shadow Map 控制。
    float3 color = Lo + ambient + emissive;

    float3 a = color * (2.51 * color + 0.03);
    float3 b = color * (2.43 * color + 0.59) + 0.14;
    color = a / b;

    return LightingOut{ float4(pow(color, float3(1.0 / 2.2)), 1.0) };
}
