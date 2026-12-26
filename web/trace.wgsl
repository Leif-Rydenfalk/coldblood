// foreman/win-8582 · Same array layout and half-open intervals as cb_trace.
struct Query { o: vec4f, d: vec4f, span: vec4f }
struct Surface { a: vec4f, b: vec4f, c: vec4f }
struct Hit { normal: vec4f, point: vec4f }
@group(0) @binding(0) var<storage, read> rays: array<Query>;
@group(0) @binding(1) var<storage, read> scene: array<Surface>;
@group(0) @binding(2) var<storage, read_write> hits: array<Hit>;

fn surface(o: vec3f, d: vec3f, lo: f32, hi: f32, s: Surface) -> vec4f {
    let miss=vec4f(0,0,0,hi);
    let a=s.a.xyz;
    let b=s.b.xyz;
    var n=vec3f(0);
    var t=hi;
    if s.a.w>0 {
        let v=a-o;
        let dd=dot(d,d);
        let proj=dot(v,d);
        let w=cross(v,d);
        let det=dd*s.a.w*s.a.w-dot(w,w);
        if det<0 { return miss; }
        let root=sqrt(det);
        t=(proj-root)/dd;
        if t<lo { t=(proj+root)/dd; }
        n=d*t-v;
    } else if s.a.w == -1 {
        let u=b-a;
        let v=s.c.xyz-a;
        let w=o-a;
        let p=cross(d,v);
        let det=dot(u,p);
        if det==0 { return miss; }
        let x=dot(w,p)/det;
        let q=cross(w,u);
        let y=dot(d,q)/det;
        if x<0 || y<0 || x+y>1 { return miss; }
        t=dot(v,q)/det;
        n=cross(u,v);
    } else if s.a.w == -2 {
        let den=dot(b,d);
        if den==0 { return miss; }
        t=dot(a-o,b)/den;
        n=b;
    } else if s.a.w == -3 {
        var enter = -3.402823e38;
        var leave = 3.402823e38;
        var en=vec3f(0);
        var ex=vec3f(0);
        for (var j=0u; j<3u; j++) {
            if b[j]<=a[j] { return miss; }
            if d[j]==0 {
                if o[j]<a[j] || o[j]>b[j] { return miss; }
                continue;
            }
            let l=(a[j]-o[j])/d[j];
            let h=(b[j]-o[j])/d[j];
            var axis=vec3f(0);
            axis[j]=sign(d[j]);
            if min(l,h)>enter {enter=min(l,h); en= -axis;}
            if max(l,h)<leave {leave=max(l,h); ex=axis;}
        }
        if enter>leave { return miss; }
        t=select(enter,leave,enter<lo);
        n=select(en,ex,enter<lo);
    }
    if !(t>=lo && t<hi) || !(dot(n,n)>0) { return miss; }
    return vec4f(normalize(n),t);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let i=id.x;
    if i>=arrayLength(&rays) || i>=arrayLength(&hits) { return; }
    let ray=rays[i];
    let o=ray.o;
    let d=ray.d;
    var hit=Hit(vec4f(0,0,0,d.w),vec4f(0));
    let end=min(arrayLength(&scene),u32(ray.span.y));
    if dot(d.xyz,d.xyz)>0 && o.w<d.w {
        for (var j=u32(ray.span.x); j<end; j++) {
            if j>=u32(ray.span.z) && j<u32(ray.span.w) { continue; }
            let candidate=surface(o.xyz,d.xyz,o.w,hit.normal.w,scene[j]);
            if candidate.w<hit.normal.w {
                hit.normal=candidate;
                hit.point=vec4f(o.xyz+d.xyz*candidate.w,f32(j+1u));
            }
        }
    }
    hits[i]=hit;
}
