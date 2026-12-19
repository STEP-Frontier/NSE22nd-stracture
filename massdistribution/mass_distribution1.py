"""Slice a Fusion 360 assembly along Z and export its mass distribution."""

import csv
import math
import os
import traceback

import adsk.core
import adsk.fusion


app = adsk.core.Application.get()
ui = app.userInterface


def _get_slice_width_mm(units_manager):
    """Ask for a positive slice width and return it in millimetres, or None."""
    value, cancelled = ui.inputBox(
        "Enter the Z slice width.  A unit may be included (for example: 10 mm).",
        "Mass distribution export",
        "10 mm",
    )
    if cancelled:
        return None

    try:
        width_internal = units_manager.evaluateExpression(value, "mm")
        width_mm = units_manager.convert(width_internal, "internalUnits", "mm")
    except Exception:
        ui.messageBox("The slice width must be a valid positive length.")
        return None

    if width_mm <= 0.0:
        ui.messageBox("The slice width must be greater than zero.")
        return None
    return width_mm


def _source_body(body_proxy):
    """Return the native body behind an assembly-context proxy."""
    try:
        return body_proxy.nativeObject or body_proxy
    except Exception:
        return body_proxy


def _collect_assembly_bodies(root_component):
    """Return solid root bodies and occurrence body proxies in root context.

    Occurrence.bRepBodies supplies proxies positioned in the root assembly, so
    nested occurrences and repeated components are measured at every instance.
    """
    bodies = []

    for body in root_component.bRepBodies:
        if body.isSolid:
            bodies.append((body, _source_body(body)))

    for occurrence in root_component.allOccurrences:
        for body_proxy in occurrence.bRepBodies:
            if body_proxy.isSolid:
                bodies.append((body_proxy, _source_body(body_proxy)))

    return bodies


def _density_kg_per_cm3(source_body):
    """Read the body/component material density through its physical properties."""
    properties = source_body.physicalProperties
    density = float(properties.density)
    if density <= 0.0:
        raise ValueError("material density is zero or unavailable")
    return density


def _material_name(source_body):
    """Return the body material name, falling back to the owning component."""
    material = getattr(source_body, "material", None)
    if material is None:
        component = getattr(source_body, "parentComponent", None)
        material = getattr(component, "material", None) if component else None
    return material.name if material else "Unassigned"


def _center_of_mass(intersection):
    """Return the geometric centroid of a transient intersection body."""
    try:
        return intersection.getPhysicalProperties(
            adsk.fusion.CalculationAccuracy.HighCalculationAccuracy
        ).centerOfMass
    except Exception as exc:
        # Temporary BReps have no material. Their volume is read directly
        # below; use a geometric bounding-box fallback only for their centroid.
        app.log(f"Transient centroid fallback: {exc}")
        bbox = intersection.boundingBox
        return adsk.core.Point3D.create(
            (bbox.minPoint.x + bbox.maxPoint.x) * 0.5,
            (bbox.minPoint.y + bbox.maxPoint.y) * 0.5,
            (bbox.minPoint.z + bbox.maxPoint.z) * 0.5,
        )


def _model_bounds(bodies):
    """Return the axis-aligned bounds for all valid assembly-context bodies."""
    min_x = min_y = min_z = float("inf")
    max_x = max_y = max_z = float("-inf")

    for body_proxy, _ in bodies:
        bbox = body_proxy.boundingBox
        if not bbox:
            continue
        min_x = min(min_x, bbox.minPoint.x)
        min_y = min(min_y, bbox.minPoint.y)
        min_z = min(min_z, bbox.minPoint.z)
        max_x = max(max_x, bbox.maxPoint.x)
        max_y = max(max_y, bbox.maxPoint.y)
        max_z = max(max_z, bbox.maxPoint.z)

    if math.isinf(min_z):
        return None
    return min_x, max_x, min_y, max_y, min_z, max_z


def _slice_box(manager, min_x, max_x, min_y, max_y, z_lower, z_upper):
    """Create one transient box that fully covers an XY slice of the model."""
    margin = 1.0  # cm; Fusion Design internal length unit.
    center = adsk.core.Point3D.create(
        (min_x + max_x) * 0.5,
        (min_y + max_y) * 0.5,
        (z_lower + z_upper) * 0.5,
    )
    box_input = adsk.core.OrientedBoundingBox3D.create(
        center,
        adsk.core.Vector3D.create(1.0, 0.0, 0.0),
        adsk.core.Vector3D.create(0.0, 1.0, 0.0),
        max(max_x - min_x + margin * 2.0, margin * 2.0),
        max(max_y - min_y + margin * 2.0, margin * 2.0),
        z_upper - z_lower,
    )
    return manager.createBox(box_input)


def run(_context):
    """Main entry point for the Fusion 360 script."""
    try:
        design = app.activeProduct
        if not isinstance(design, adsk.fusion.Design):
            ui.messageBox("Active document is not a Fusion design.")
            return

        units_manager = design.unitsManager
        slice_width_mm = _get_slice_width_mm(units_manager)
        if slice_width_mm is None:
            return
        slice_width_internal = units_manager.convert(slice_width_mm, "mm", "internalUnits")

        bodies = _collect_assembly_bodies(design.rootComponent)
        if not bodies:
            ui.messageBox("No solid bodies were found in the assembly.")
            return

        bounds = _model_bounds(bodies)
        if bounds is None:
            ui.messageBox("No valid body bounding boxes were found.")
            return
        min_x, max_x, min_y, max_y, min_z, max_z = bounds

        output_dir = os.path.join(os.path.expanduser("~"), "Documents")
        os.makedirs(output_dir, exist_ok=True)
        csv_path = os.path.join(output_dir, f"{app.activeDocument.name}_slice_mass_debug.csv")
        if os.path.exists(csv_path):
            base_name, extension = os.path.splitext(csv_path)
            index = 1
            while os.path.exists(f"{base_name}_{index}{extension}"):
                index += 1
            csv_path = f"{base_name}_{index}{extension}"

        manager = adsk.fusion.TemporaryBRepManager.get()
        slice_count = max(1, int(math.ceil((max_z - min_z) / slice_width_internal)))
        missing_materials = []

        with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow([
                "z_lower", "z_upper", "z_center", "mass_g",
                "linear_density_g_per_mm", "cg_x", "cg_y", "cg_z",
                "volume_cm3", "body_names", "body_materials",
            ])

            for index in range(slice_count):
                z_lower = min_z + index * slice_width_internal
                z_upper = min(max_z, z_lower + slice_width_internal)
                if z_upper <= z_lower:
                    break

                total_mass_g = 0.0
                total_volume_cm3 = 0.0
                moment_x = moment_y = moment_z = 0.0
                body_names = []
                material_names = []

                for body_proxy, source_body in bodies:
                    bbox = body_proxy.boundingBox
                    # Fast rejection before the more expensive Boolean operation.
                    if bbox.maxPoint.z <= z_lower or bbox.minPoint.z >= z_upper:
                        continue

                    try:
                        intersection = manager.copy(body_proxy)
                        tool = _slice_box(manager, min_x, max_x, min_y, max_y, z_lower, z_upper)
                        if not manager.booleanOperation(
                            intersection,
                            tool,
                            adsk.fusion.BooleanTypes.IntersectionBooleanType,
                        ):
                            continue

                        # This property is available on a temporary solid and
                        # does not depend on the temporary body's material.
                        volume_cm3 = float(intersection.volume)
                        if volume_cm3 <= 0.0:
                            continue

                        name = getattr(source_body, "name", "Unnamed body")
                        material_name = _material_name(source_body)
                        body_names.append(name)
                        material_names.append(material_name)
                        total_volume_cm3 += volume_cm3

                        density = _density_kg_per_cm3(source_body)
                        # density [kg/cm^3] * volume [cm^3] * 1000 = grams.
                        mass_g = volume_cm3 * density * 1000.0
                        cg = _center_of_mass(intersection)
                        total_mass_g += mass_g
                        moment_x += mass_g * units_manager.convert(cg.x, "internalUnits", "mm")
                        moment_y += mass_g * units_manager.convert(cg.y, "internalUnits", "mm")
                        moment_z += mass_g * units_manager.convert(cg.z, "internalUnits", "mm")
                        app.log(
                            f"Slice {index + 1}, {name}: volume={volume_cm3} cm^3, "
                            f"material={material_name}, density={density} kg/cm^3, mass={mass_g} g"
                        )
                    except Exception as exc:
                        name = getattr(source_body, "name", "Unnamed body")
                        app.log(f"Skipped mass for {name}: {exc}")
                        missing_materials.append(name)

                z_lower_mm = units_manager.convert(z_lower, "internalUnits", "mm")
                z_upper_mm = units_manager.convert(z_upper, "internalUnits", "mm")
                thickness_mm = z_upper_mm - z_lower_mm
                if total_mass_g > 0.0:
                    cg_x = moment_x / total_mass_g
                    cg_y = moment_y / total_mass_g
                    cg_z = moment_z / total_mass_g
                else:
                    cg_x = cg_y = cg_z = 0.0

                writer.writerow([
                    round(z_lower_mm, 6), round(z_upper_mm, 6),
                    round((z_lower_mm + z_upper_mm) * 0.5, 6),
                    round(total_mass_g, 6),
                    round(total_mass_g / thickness_mm, 6) if thickness_mm > 0.0 else 0.0,
                    round(cg_x, 6), round(cg_y, 6), round(cg_z, 6),
                    round(total_volume_cm3, 9), "; ".join(body_names), "; ".join(material_names),
                ])

        notice = f"CSV export complete.\nSaved to:\n{csv_path}"
        if missing_materials:
            names = ", ".join(sorted(set(missing_materials)))
            notice += f"\n\nSkipped bodies (see Text Commands): {names}"
        ui.messageBox(notice)

    except Exception:
        app.log(f"Failed:\n{traceback.format_exc()}")
        ui.messageBox("Failed to create mass distribution CSV.\nSee the Text Commands window for details.")
