export function readinessMiddleware(instanceToken) {
  return (request, response, next) => {
    if (request.method !== "GET" || request.url !== "/__resonant/instance") return next();
    response.setHeader("Content-Type", "application/json");
    response.setHeader("Cache-Control", "no-store");
    if (instanceToken) response.setHeader("X-Resonant-Instance", instanceToken);
    response.end(JSON.stringify({ service: "resonant-ui", protocol: 1 }));
  };
}
