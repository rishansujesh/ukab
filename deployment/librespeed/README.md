# LibreSpeed VM Deployment

This service provides the speed test backend endpoints used by the Internet Speed Map project.

LibreSpeed is deployed on a separate GCP VM. It is not part of the local React + Flask app runtime in this repo.

## SSH into the VM

Use your VM details:

```bash
ssh <USERNAME>@<VM_EXTERNAL_IP>
```

Example:

```bash
ssh student@34.123.45.67
```

## Copy deployment files to the VM

From your local machine, copy this folder (or only the compose file):

```bash
scp -r deployment/librespeed <USERNAME>@<VM_EXTERNAL_IP>:~/deployment/
```

Or just the compose file:

```bash
scp deployment/librespeed/docker-compose.yml <USERNAME>@<VM_EXTERNAL_IP>:~/librespeed-docker-compose.yml
```

## Run LibreSpeed on the VM

If you copied the folder:

```bash
cd ~/deployment/librespeed
docker compose up -d
```

If you copied only the compose file:

```bash
mkdir -p ~/librespeed
mv ~/librespeed-docker-compose.yml ~/librespeed/docker-compose.yml
cd ~/librespeed
docker compose up -d
```

## Verify endpoints

After the container starts, test these from your browser or curl:

- `/getIP.php`
- `/empty.php`
- `/garbage.php`

Example:

```bash
curl http://<VM_EXTERNAL_IP>/getIP.php
curl -I http://<VM_EXTERNAL_IP>/empty.php
curl -I http://<VM_EXTERNAL_IP>/garbage.php
```

## Data flow note

Flask remains the system of record for submissions and stored results.
LibreSpeed is used only for running the speed test backend endpoints.
