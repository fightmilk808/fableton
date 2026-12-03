#version 330
// Shared by every trip-video pass. All levels are 0..1, already smoothed on the CPU from the mix's stems.
uniform vec2 uRes;
uniform vec2 uCenter;      // picture centre in p units (moves right of the tracklist panel)
uniform float uT;          // mix time, seconds
uniform float uFlow;       // motion clock: runs faster when the mix is loud, never backwards
uniform float uBeatN;      // beats since the mix started (fraction = phase in the beat)
uniform float uKick, uSnare, uHat;      // drum-stem hits (low, mid, top band), fast attack, short release
uniform float uBass, uOther, uVox;      // stem levels
uniform float uVoxHit;     // vocal-stem onsets: the ear-candy sounds
uniform float uLoud;       // mix loudness
uniform float uHue;        // slow drift from the music's brightness
uniform float uMode;       // world variant, 0 or 1
uniform vec3 uPal[4];      // four colours, cycled
uniform sampler2D uSpec;   // 64 log bands of the mix, 40 Hz .. 12 kHz
uniform sampler2D uPrev;   // the last finished frame (feedback)
out vec4 fragColor;

#define PI 3.14159265359
#define TAU 6.28318530718

vec3 pal(float t) {
    float x = fract(t) * 4.0;
    int i = int(floor(x));
    return mix(uPal[i], uPal[(i + 1) % 4], smoothstep(0.0, 1.0, fract(x)));
}
mat2 rot(float a) { float c = cos(a), s = sin(a); return mat2(c, -s, s, c); }
float spec(float x) { return texture(uSpec, vec2(clamp(x, 0.0, 1.0), 0.5)).r; }
vec2 uvOf(vec2 p) { return ((p + uCenter) * uRes.y / uRes + 1.0) * 0.5; }

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}
vec2 hash22(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}
float vnoise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash12(i), hash12(i + vec2(1.0, 0.0)), u.x),
               mix(hash12(i + vec2(0.0, 1.0)), hash12(i + vec2(1.0, 1.0)), u.x), u.y);
}
float fbm(vec2 p) {
    float v = 0.0, a = 0.5;
    mat2 m = mat2(1.6, 1.2, -1.2, 1.6);
    for (int i = 0; i < 5; i++) { v += a * vnoise(p); p = m * p; a *= 0.5; }
    return v;
}
vec2 kaleido(vec2 p, float n) {
    float s = TAU / n;
    float a = mod(atan(p.y, p.x), s);
    a = abs(a - s * 0.5);
    return length(p) * vec2(cos(a), sin(a));
}
vec2 cmul(vec2 a, vec2 b) { return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
vec2 cdiv(vec2 a, vec2 b) { return vec2(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y) / dot(b, b); }
vec3 hueShift(vec3 c, float h) {
    const mat3 toYIQ = mat3(0.299, 0.596, 0.211, 0.587, -0.274, -0.523, 0.114, -0.322, 0.312);
    const mat3 toRGB = mat3(1.0, 1.0, 1.0, 0.956, -0.272, -1.106, 0.621, -0.647, 1.703);
    vec3 yiq = toYIQ * c;
    yiq.yz = rot(h * TAU) * yiq.yz;
    return toRGB * yiq;
}
