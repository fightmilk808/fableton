// Record change: the incoming world melts out from the middle through a noisy, glowing edge.
uniform sampler2D uA, uB;   // A = incoming, B = outgoing
uniform float uK;           // 0 = all B .. 1 = all A
void main() {
    vec2 uv = gl_FragCoord.xy / uRes;
    vec2 p = (gl_FragCoord.xy * 2.0 - uRes) / uRes.y - uCenter;
    float n = fbm(p * 2.2 + uT * 0.4);
    float wob = sin(PI * uK);
    vec2 g = vec2(fbm(p * 3.0 + 11.0 + uT), fbm(p * 3.0 - 7.0 - uT)) - 0.5;
    vec3 a = texture(uA, uv + g * 0.06 * wob).rgb;
    vec3 b = texture(uB, uv - g * 0.06 * wob).rgb;
    float m = smoothstep(-0.06, 0.06, uK * 2.2 - 0.25 - length(p) * 0.55 + (n - 0.5) * 0.7);
    float edge = 1.0 - abs(2.0 * m - 1.0);
    vec3 col = mix(b, a, m) + pal(n + uHue) * pow(edge, 3.0) * 1.6 * wob;
    fragColor = vec4(col, 1.0);
}
