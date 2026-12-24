from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("main", "0087_reset_recent_prompt_history")]

    operations = [
        migrations.AlterField(
            model_name="globalsettings",
            name="disk_usage_max_percent",
            field=models.FloatField(blank=True, null=True),
        ),
        migrations.AddField(
            model_name="globalsettings",
            name="worker_memory_max",
            field=models.CharField(blank=True, max_length=8),
        ),
    ]
