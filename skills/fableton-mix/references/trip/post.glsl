// Everything after the world: kick punch-in, chromatic split on the ear candy, bloom, feedback trails,
// a ripple and hue flip on each listed ear-candy sound, the record-change flash, tone map, vignette, grain.
uniform sampler2D uScene;
uniform float uFeedback, uFlash, uEvent, uFade;
void main() {
    vec2 uv = gl_FragCoord.xy / uRes;
    vec2 c = uvOf(vec2(0.0));
    vec2 asp = vec2(uRes.x / uRes.y, 1.0);
    vec2 d = (uv - c) * asp;
    float r = length(d);
    float punch = 1.0 - 0.032 * uKick - 0.012 * uSnare;
    float wave = uEvent * sin(r * 38.0 - (1.0 - uEvent) * 26.0) * 0.012 * exp(-r * 1.2);
    vec2 sd = d * punch + (d / max(r, 1e-4)) * wave;
    vec2 suv = c + sd / asp;
    float ca = 0.0012 + 0.007 * uVoxHit + 0.005 * uEvent + 0.002 * uSnare;
    vec3 col = vec3(texture(uScene, c + sd * (1.0 + ca) / asp).r, texture(uScene, suv).g,
                    texture(uScene, c + sd * (1.0 - ca) / asp).b);
    vec3 bloom = textureLod(uScene, suv, 3.0).rgb * 0.45 + textureLod(uScene, suv, 5.0).rgb * 0.35 +
                 textureLod(uScene, suv, 7.0).rgb * 0.3;
    col += max(bloom - 0.3, 0.0) * (0.5 + 0.9 * uLoud);
    vec2 fd = d * (0.982 - 0.012 * uBass);
    fd *= rot(0.003 + 0.006 * uOther);
    vec3 prev = hueShift(texture(uPrev, c + fd / asp).rgb, 0.012 + 0.04 * uSnare);
    col += max(prev * uFeedback * (0.9 + 0.3 * uLoud) - col, 0.0) * 0.92;
    col = mix(col, hueShift(col, 0.5), 0.55 * uEvent * uEvent);
    col = 1.0 - exp(-max(col, 0.0) * 1.15);
    col += uFlash * 0.7;
    col *= 1.0 - 0.5 * pow(clamp(length((uv - 0.5) * vec2(1.0, 0.85)) * 1.3, 0.0, 1.0), 2.4);
    col += (hash12(gl_FragCoord.xy + fract(uT * 7.13) * 311.0) - 0.5) * 0.035;
    fragColor = vec4(clamp(col * uFade, 0.0, 1.0), 1.0);
}
