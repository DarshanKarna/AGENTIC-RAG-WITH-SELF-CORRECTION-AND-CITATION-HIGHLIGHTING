export default function handler(req, res) {
  res.status(501).json({
    detail: "Uploading documents is turned off in the web demo. Run the full system locally to index your own PDFs.",
  });
}
