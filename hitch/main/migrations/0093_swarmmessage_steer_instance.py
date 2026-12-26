import django.db.models.deletion
from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("main", "0092_shared_pr_observation")]

    operations = [
        migrations.AddField(
            model_name="swarmmessage",
            name="steer_instance",
            field=models.ForeignKey(
                null=True, on_delete=django.db.models.deletion.SET_NULL, related_name="+", to="main.codexinstance",
            ),
        ),
    ]
