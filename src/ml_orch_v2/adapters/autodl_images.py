"""AutoDL image profiles, warm handoff checks and durable private image saves."""

from __future__ import annotations

import hashlib
import http.client
import json
import time
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

from ..types import CapacityUnavailable, EnsureSpec, Json, OrchError, TaskSpec
from .autodl_client import (
    BOOTING_STATUSES,
    GONE_STATUSES,
    IMAGE_DONE,
    MODEL_BY_SPEC,
    SAVING_STATUSES,
    STOPPED_STATUSES,
    STOPPING_STATUSES,
    AutoDLClient,
    Clock,
    InstanceProof,
    Shape,
)
from .remote import RemoteConfig, lease, slot_lock, write_marker

DEFAULT_IMAGE_UUID = "base-image-l2t43iu6uk"


@dataclass(frozen=True)
class ImageProfile:
    image_uuid: str
    cuda_v_from: int
    python: str
    min_cuda: int = 0


def parse_image_profiles(
    entries: dict[str, Json] | None, cuda_v_from: int, python: str
) -> dict[str, ImageProfile]:
    if entries is None:
        return {}
    if not isinstance(entries, dict):
        raise TypeError("AutoDL image_profiles must be a table of named profiles")
    profiles: dict[str, ImageProfile] = {}
    for name, entry in entries.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(entry, dict):
            raise ValueError("invalid AutoDL image_profiles entry")
        image = entry.get("image_uuid")
        cuda = entry.get("cuda_v_from", cuda_v_from)
        executable = entry.get("python", python)
        minimum = entry.get("min_cuda", 0)
        if (
            entry.keys() - {"image_uuid", "cuda_v_from", "python", "min_cuda"}
            or not isinstance(image, str)
            or not image.strip()
            or type(cuda) is not int
            or cuda <= 0
            or not isinstance(executable, str)
            or not executable.strip()
            or type(minimum) is not int
            or minimum < 0
        ):
            raise ValueError(
                f"invalid AutoDL image_profiles.{name}: expected image_uuid, integer cuda_v_from "
                "and min_cuda, and a Python executable path"
            )
        profiles[name] = ImageProfile(image.strip(), cuda, executable.strip(), minimum)
    return profiles


class _ImageSettings(Protocol):
    image_uuid: str
    cuda_v_from: int
    image_profiles: dict[str, ImageProfile]
    shapes: dict[str, Shape]
    remote: RemoteConfig


def resolve_image(settings: _ImageSettings, hardware: str, task: TaskSpec | None = None) -> ImageProfile:
    """Resolve profile names or literal UUIDs identically during planning and creation."""
    name = (task.image_uuid if task and task.image_uuid else settings.image_uuid).strip()
    return validate_image(
        settings, hardware, settings.image_profiles.get(name) or _by_uuid(settings, name), task
    )


def _by_uuid(settings: _ImageSettings, uid: str) -> ImageProfile:
    return next(
        (p for p in settings.image_profiles.values() if p.image_uuid == uid),
        ImageProfile(uid, settings.cuda_v_from, settings.remote.python),
    )


def resolve_pinned_image(
    settings: _ImageSettings, spec: EnsureSpec, profile: ImageProfile, snap: Json
) -> ImageProfile | None:
    installed = str(snap.get("image_uuid") or "").strip()
    if not installed:
        return None
    if installed == profile.image_uuid:
        return profile
    if spec.task.image_uuid:
        raise OrchError("AutoDL pinned instance image_uuid mismatch")
    # The installed UUID is literal, even if it happens to be a profile name.
    return validate_image(settings, spec.offer.hardware, _by_uuid(settings, installed), spec.task)


def validate_image(
    settings: _ImageSettings, hardware: str, profile: ImageProfile, task: TaskSpec | None
) -> ImageProfile:
    if task and task.cuda_v_from is not None:
        profile = replace(profile, cuda_v_from=task.cuda_v_from)
    shape = settings.shapes.get(hardware)
    model = MODEL_BY_SPEC.get(shape[0].lower()) if shape else None
    blackwell = hardware.lower() in {"pro6000", "5090-32g"} or model in {"Pro6000", "5090-32G"}
    if blackwell and (profile.image_uuid == DEFAULT_IMAGE_UUID or profile.cuda_v_from < 128):
        raise OrchError(
            f"AutoDL {hardware} (Blackwell, sm_120) requires a CUDA 12.8+ private/custom "
            f"image_uuid and cuda_v_from=128 or higher. The legacy {DEFAULT_IMAGE_UUID} "
            "image is incompatible."
        )
    if profile.cuda_v_from < profile.min_cuda:
        raise OrchError(
            f"AutoDL image {profile.image_uuid} requires cuda_v_from >= {profile.min_cuda} "
            "(profile min_cuda)"
        )
    return profile


def verify_warm_endpoint(root: Path, did: str, generation: int, image_uuid: str) -> Json:
    """Check the recorded image before reserving a new generation, even after config changes."""
    path = lease(root, did) / str(generation) / "endpoint"
    try:
        endpoint = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CapacityUnavailable("AutoDL endpoint missing or unreadable for reuse") from exc
    if not isinstance(endpoint, dict) or not endpoint.get("image_uuid"):
        raise CapacityUnavailable("AutoDL warm instance image_uuid unknown")
    if endpoint["image_uuid"] != image_uuid:
        raise OrchError(
            f"AutoDL warm instance image_uuid mismatch ({endpoint['image_uuid']} != {image_uuid})"
        )
    return endpoint


class _ImageLeases(Protocol):
    """Lease ownership and shutdown remain with the compute adapter."""

    root: Path
    image_lock_root: Path
    pinned_instance_uuid: str | None
    save_image_timeout_s: float

    def _observe_instance(self, d: Path, backend_ref: str | None = None) -> InstanceProof: ...
    def _remember_uuid(self, d: Path, uid: str) -> None: ...
    def _owner(self) -> str: ...
    def _recorded_uuid(self, d: Path, backend_ref: str | None = None) -> str: ...
    def _unadopted_pin(self, first: Path, recorded: str) -> bool: ...
    def _retire_tunnel(self, d: Path) -> str | None: ...
    def _cleanup_pinned(self, did: str, status: str) -> str | None: ...
    def _power_off(self, did: str, uid: str, status: str) -> None: ...


class AutoDLImageManager:
    def __init__(self, leases: _ImageLeases, client: AutoDLClient, *, clock: Clock = time) -> None:
        self._leases = leases
        self._client = client
        self._clock = clock

    def image_name_lock(self, name: str) -> Path:
        return (
            self._leases.image_lock_root / "image_name_locks" / hashlib.sha256(name.encode()).hexdigest()
        )

    @staticmethod
    def read_image_claims(directory: Path) -> dict[str, Json]:
        """Under the name lock, keep each lease's unresolved deadline or claimed UUID."""
        try:
            claims: dict[str, Json] = json.loads((directory / "claims.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        return claims

    def find_saved_image_status(
        self, did: str, image_uuid: str, image_name: str, before_uuids: set[str]
    ) -> tuple[str | None, str | None]:
        directory = self.image_name_lock(image_name)
        claims = self.read_image_claims(directory)
        image_uuid = image_uuid or claims.get(did, {}).get("image_uuid", "")
        others = {claim.get("image_uuid", "") for owner, claim in claims.items() if owner != did}
        other_unresolved = any(
            not claim.get("image_uuid") for owner, claim in claims.items() if owner != did
        )
        # With two unresolved requests a new name alone proves neither owner.
        if image_uuid in others:
            return None, None
        matches = []
        for img in self._client.list_private_images():
            uid = str(img.get("image_uuid") or "")
            name = str(img.get("image_name") or img.get("name") or "")
            if image_uuid and uid == image_uuid:
                return uid, str(img.get("status") or "").lower()
            if (
                not image_uuid
                and not other_unresolved
                and uid
                and uid not in before_uuids
                and uid not in others
                and name == image_name
            ):
                matches.append((uid, str(img.get("status") or "").lower()))
        if len(matches) == 1:
            claims[did] = {"image_uuid": matches[0][0]}
            write_marker(directory / "claims.json", json.dumps(claims))
            return matches[0]
        return None, None

    def saving_image_active(self, d: Path) -> bool:
        marker = d / "saving_image.json"
        try:
            intent = json.loads(marker.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return False
        return self._clock.time() < float(intent["deadline"])

    def save_image(self, device_lease_id: str, image_name: str, backend_ref: str | None = None) -> str:
        """Safely power off the instance, save its system disk as a private image, and wait until finished."""
        clean_name = image_name.strip()
        if not clean_name:
            raise OrchError("image_name must be non-empty")
        d = lease(self._leases.root, device_lease_id)
        save_marker = d / "saving_image.json"
        proof, save_deadline = self._begin_save(d, clean_name, backend_ref)
        instance_uuid = proof.uid
        keep_marker = False
        try:
            self._stop_before_save(device_lease_id, proof)
            # Serialize the baseline, POST and ACK with recovery of the same name.
            directory = self.image_name_lock(clean_name)
            with slot_lock(directory, timeout=max(0.0, save_deadline - self._clock.time())):
                claims = self.read_image_claims(directory)
                intent = self._publish_intent(
                    d, instance_uuid, clean_name, save_deadline, claims, directory
                )
                keep_marker = True
                try:
                    res = self._client.save_image_request(instance_uuid, clean_name)
                except OrchError:
                    keep_marker = False
                    raise
                except OSError as exc:
                    # The HTTP transport wraps status errors in a redacted OSError.
                    keep_marker = not any(
                        isinstance(err, FileNotFoundError)
                        or (isinstance(err, OSError) and 400 <= (err.errno or 0) < 500)
                        for err in (exc, exc.__cause__)
                    )
                    raise
                finally:
                    if not keep_marker:
                        del claims[device_lease_id]
                        write_marker(directory / "claims.json", json.dumps(claims))
                self._record_ack(directory, save_marker, claims, intent, res)
        finally:
            if not keep_marker:
                with slot_lock(d):
                    save_marker.unlink(missing_ok=True)
        return self.resume_image_save(device_lease_id, clean_name, backend_ref=backend_ref)

    def _begin_save(
        self, d: Path, clean_name: str, backend_ref: str | None
    ) -> tuple[InstanceProof, float]:
        device_lease_id = d.name
        save_marker = d / "saving_image.json"
        with slot_lock(d):
            if self.saving_image_active(d):
                raise OrchError("AutoDL image save already in progress")
            if backend_ref and not self._leases.pinned_instance_uuid:
                self._leases._remember_uuid(d, backend_ref)
            proof = self._leases._observe_instance(d, backend_ref)
            if proof.state != "PRESENT" or (backend_ref and proof.uid != backend_ref):
                raise OrchError(proof.warning or f"AutoDL instance not found for {device_lease_id}")
            instance_uuid, status = proof.uid, proof.status
            self._leases._remember_uuid(d, instance_uuid)
            self._leases._retire_tunnel(d)
            self._leases._cleanup_pinned(device_lease_id, status)
            save_deadline = self._clock.time() + self._leases.save_image_timeout_s
            write_marker(
                save_marker,
                json.dumps(
                    {
                        "instance_uuid": instance_uuid,
                        "image_uuid": "",
                        "image_name": clean_name,
                        "deadline": save_deadline,
                    }
                ),
            )
            return proof, save_deadline

    def _stop_before_save(self, did: str, proof: InstanceProof) -> None:
        instance_uuid, status = proof.uid, proof.status
        if status in STOPPED_STATUSES:
            return
        if status not in STOPPING_STATUSES:
            self._leases._power_off(did, instance_uuid, status)
        stop_deadline = self._clock.time() + 120.0
        while True:
            try:
                snap = self._client.instance_snapshot(instance_uuid)
                status = str(snap.get("status") or "").lower()
            except OSError:
                status = ""
            if status in STOPPED_STATUSES:
                break
            if status in GONE_STATUSES:
                raise OrchError(f"AutoDL instance already gone before save_image: {instance_uuid}")
            if self._clock.time() >= stop_deadline:
                raise TimeoutError(f"AutoDL instance did not power off before save_image: {status}")
            self._clock.sleep(2.0)

    def _publish_intent(
        self,
        d: Path,
        instance_uuid: str,
        clean_name: str,
        save_deadline: float,
        claims: dict[str, Json],
        directory: Path,
    ) -> Json:
        intent: Json = {
            "instance_uuid": instance_uuid,
            "image_uuid": "",
            "image_name": clean_name,
            "before_uuids": sorted(i["image_uuid"] for i in self._client.list_private_images()),
            "deadline": save_deadline,
            "ambiguous": True,
        }
        if self._clock.time() >= save_deadline:
            raise TimeoutError("AutoDL save_image timed out before request")
        # Publish both barriers before the non-idempotent POST.
        claims[d.name] = {"deadline": save_deadline}
        write_marker(directory / "claims.json", json.dumps(claims))
        write_marker(d / "saving_image.json", json.dumps(intent))
        return intent

    @staticmethod
    def _record_ack(
        directory: Path, save_marker: Path, claims: dict[str, Json], intent: Json, res: Json
    ) -> None:
        data = res.get("data")
        image_uuid = data.get("image_uuid") if isinstance(data, dict) else data
        if isinstance(image_uuid, str) and image_uuid:
            claims[save_marker.parent.name] = {"image_uuid": image_uuid}
            write_marker(directory / "claims.json", json.dumps(claims))
            intent["image_uuid"] = image_uuid
        intent["ambiguous"] = False
        write_marker(save_marker, json.dumps(intent))

    def resume_image_save(self, did: str, name: str, backend_ref: str | None = None) -> str:
        """Observe a previous controller's request without issuing another save."""
        d = lease(self._leases.root, did)
        marker = d / "saving_image.json"
        with slot_lock(d):
            if backend_ref and not self._leases.pinned_instance_uuid:
                self._leases._remember_uuid(d, backend_ref)
            intent = json.loads(marker.read_text(encoding="utf-8"))
            if intent.get("image_name") != name.strip():
                raise OrchError("AutoDL image save name mismatch")
            if backend_ref and intent["instance_uuid"] != backend_ref:
                raise OrchError("AutoDL image save instance UUID mismatch")
            if self._leases.pinned_instance_uuid and (
                self._leases._owner() != did
                or self._leases.pinned_instance_uuid != intent["instance_uuid"]
                or self._leases._unadopted_pin(d / "1", self._leases._recorded_uuid(d))
            ):
                raise OrchError("AutoDL pinned image source not owned")
            self._leases._remember_uuid(d, intent["instance_uuid"])
        deadline = float(intent["deadline"])
        terminal = False
        try:
            if "before_uuids" not in intent:
                raise OrchError("Interrupted before the image save request")
            uid = self._wait_image(
                did,
                intent["instance_uuid"],
                intent["image_uuid"],
                intent["image_name"],
                set(intent["before_uuids"]),
                deadline,
            )
            terminal = True
            return uid
        except OrchError:
            # _wait_image only raises this for a confirmed failed image.
            terminal = True
            raise
        finally:
            if terminal or self._clock.time() >= deadline:
                with slot_lock(d):
                    if marker.exists() and json.loads(marker.read_text(encoding="utf-8")) == intent:
                        marker.unlink()

    def _wait_image(
        self,
        did: str,
        instance_uuid: str,
        image_uuid: str,
        clean_name: str,
        before_uuids: set[str],
        save_deadline: float,
    ) -> str:
        # Step 3: Poll instance status & private images list until finished.
        while True:
            matched_uid, img_status = None, None
            with suppress(OSError, http.client.HTTPException, OrchError):
                inst_status = str(
                    self._client.instance_snapshot(instance_uuid).get("status") or ""
                ).lower()
                if inst_status and inst_status not in SAVING_STATUSES:
                    directory = self.image_name_lock(clean_name)
                    with slot_lock(directory, timeout=max(0.0, save_deadline - self._clock.time())):
                        matched_uid, img_status = self.find_saved_image_status(
                            did, image_uuid, clean_name, before_uuids
                        )
            if matched_uid:
                image_uuid = matched_uid
                if img_status in ("failed", "error"):
                    raise OrchError(f"AutoDL save_image failed for {image_uuid}: {img_status}")
                if img_status in IMAGE_DONE:
                    return image_uuid
            if self._clock.time() >= save_deadline:
                raise TimeoutError(f"AutoDL save_image timed out waiting for {image_uuid or clean_name}")
            self._clock.sleep(3.0)

    def power_off_for_image(self, did: str, backend_ref: str | None = None) -> None:
        """Stop compute billing while preserving the instance and image-save intent."""
        d = lease(self._leases.root, did)
        with slot_lock(d):
            if self.saving_image_active(d):
                return
            proof = self._leases._observe_instance(d, backend_ref)
            if proof.state != "PRESENT":
                raise OrchError(proof.warning or "AutoDL image source not found")
            if proof.status in STOPPING_STATUSES | STOPPED_STATUSES | SAVING_STATUSES:
                return
            if proof.status not in BOOTING_STATUSES | {"running"}:
                raise OrchError("AutoDL image source state not confirmed")
            self._leases._retire_tunnel(d)
            self._leases._cleanup_pinned(did, proof.status)
            self._leases._power_off(did, proof.uid, proof.status)
