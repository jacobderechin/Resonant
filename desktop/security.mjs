export function isAllowedOrigin(url, allowedOrigin) {
  try {
    return new URL(url).origin === allowedOrigin;
  } catch {
    return false;
  }
}
