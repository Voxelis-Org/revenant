// The Cloudflare Worker behind https://app.revenant.voxelis.in: forwards every request to the hosted
// site on Modal (REVENANT_UPSTREAM, "<workspace>--revenant.modal.run", infra/modal/site.py), as
// omnisplat.voxelis.in does. It passes the visitor's address for the sign-in limiter (api/site.py).
export default {
  async fetch(request, env) {
    if (!env.REVENANT_UPSTREAM) {
      return new Response("The site's address is not configured.", { status: 502 });
    }
    const url = new URL(request.url);
    url.hostname = env.REVENANT_UPSTREAM;
    const upstream = new Request(url, request);
    upstream.headers.set("X-Forwarded-For", request.headers.get("CF-Connecting-IP") || "");
    return fetch(upstream);
  },
};
