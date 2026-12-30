from django.db import migrations, models


def reopen_dms(apps, schema_editor):
    apps.get_model("main", "SwarmBoard").objects.filter(first__isnull=False, archived=True).update(archived=False)


class Migration(migrations.Migration):
    dependencies = [
        ("main", "0095_sessionmetadata_quota_watch"),
    ]

    operations = [
        migrations.RemoveConstraint(model_name="swarmboard", name="swarm_board_or_pair"),
        migrations.AddConstraint(
            model_name="swarmboard",
            constraint=models.CheckConstraint(
                condition=(
                    models.Q(first__isnull=True, second__isnull=True)
                    | models.Q(first__isnull=False, second__isnull=False, first__lt=models.F("second"))
                ),
                name="swarm_board_or_pair",
            ),
        ),
        migrations.RunPython(migrations.RunPython.noop, reopen_dms),
    ]
