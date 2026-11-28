// shared request checks for the web-demo functions (files starting with _
// are not routes)
const ALLOWED = [
  /^https:\/\/(www\.)?darshankarna\.com\.np$/,
  /^https:\/\/[a-z0-9-]+\.vercel\.app$/,
  /^http:\/\/localhost(:\d+)?$/,
];

export function originAllowed(req) {
  const origin = req.headers.origin;
  return !origin || ALLOWED.some((re) => re.test(origin));
}
