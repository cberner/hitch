from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("main", "0096_archive_swarm_dms")]

    operations = [
        migrations.AddField(
            model_name="codexinstance",
            name="pane_events",
            field=models.JSONField(blank=True, default=dict),
        ),
        migrations.AddField(
            model_name="sessionmetadata",
            name="status_bullets",
            field=models.JSONField(blank=True, default=list),
        ),
    ]
