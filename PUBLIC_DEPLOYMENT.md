# CricketVision AI — Public Deployment

Start the application with:

    python run_release.py

The public gateway runs on localhost port 5180.
The inference, pitch, report and frontend services
must remain accessible only on the internal network.

Configure an HTTPS reverse proxy to port 5180.
Do not publish ports 8000, 8001, 8002 or 5173.

Use persistent private storage for uploaded videos,
analysis jobs, anonymous sessions and OCR caches.

No access code or registration is required.

The anonymous gateway uses one worker and retains
the demonstration upload quotas. A production host
also needs request timeouts, storage quotas, upload
retention and abuse monitoring.

Never commit private_data, session databases,
uploaded footage or authentication credentials.

Independent accuracy and populated pitch heatmap
validation remain pending.
