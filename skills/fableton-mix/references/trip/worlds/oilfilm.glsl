// An oil film: flowing thickness turned into interference colours; ear-candy hits ring out across it.
// mode 0: the palette mixed in; mode 1: hot above, cold below.
float h(vec2 q) {
    float t = uFlow * 0.1;
    return fbm(q * 1.5 + vec2(fbm(q * 2.0 + t), fbm(q * 2.0 - t + 4.0)) * (1.5 + 1.2 * uBass));
}
vec3 scene(vec2 uv, vec2 p) {
    vec2 q = p * 1.2 * rot(uFlow * 0.015);
    float r = length(p);
    float hh = h(q);
    hh += 0.08 * (uVoxHit + 0.5 * uKick) * sin(r * 30.0 - uT * 12.0) * exp(-r * 1.5);
    float th = hh * 3.0 + uHue;
    vec3 film = 0.5 + 0.5 * cos(TAU * (th * vec3(1.0, 1.18, 1.37) + vec3(0.0, 0.1, 0.2)));
    vec3 tint = uMode < 0.5 ? pal(th * 0.5) : mix(pal(th * 0.4), pal(th * 0.4 + 0.5), smoothstep(-0.3, 0.3, p.y));
    vec3 col = mix(film, tint, 0.5);
    float e = 0.01;
    vec2 g = vec2(h(q + vec2(e, 0.0)) - hh, h(q + vec2(0.0, e)) - hh) / e;
    float spec_ = pow(clamp(dot(normalize(vec3(-g, 1.0)), normalize(vec3(0.4, 0.5, 1.0))), 0.0, 1.0), 24.0);
    col *= 0.3 + 1.2 * pow(hh, 1.5);
    col += vec3(1.0) * spec_ * (0.3 + 0.8 * uSnare);
    return col;
}
