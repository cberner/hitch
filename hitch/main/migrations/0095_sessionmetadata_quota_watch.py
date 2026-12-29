from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("main", "0094_swarm_board_subscriptions"),
    ]

    operations = [
        migrations.AddField(
            model_name="sessionmetadata",
            name="quota_watch",
            field=models.JSONField(blank=True, null=True),
        ),
    ]
