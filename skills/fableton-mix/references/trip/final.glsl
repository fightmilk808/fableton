// The finished picture with the tracklist panel on top, flipped so rows read back top first.
uniform sampler2D uPost, uPanel;
uniform float uPanelOn;
void main() {
    vec2 uv = gl_FragCoord.xy / uRes;
    vec3 col = texture(uPost, vec2(uv.x, 1.0 - uv.y)).rgb;
    vec4 pn = texture(uPanel, uv) * uPanelOn;
    fragColor = vec4(mix(col, pn.rgb, pn.a), 1.0);
}
