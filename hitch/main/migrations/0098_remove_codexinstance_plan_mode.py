from django.db import migrations


class Migration(migrations.Migration):
    dependencies = [("main", "0097_sessionmetadata_status_bullets")]

    operations = [
        migrations.RemoveField(model_name="codexinstance", name="plan_mode"),
    ]
