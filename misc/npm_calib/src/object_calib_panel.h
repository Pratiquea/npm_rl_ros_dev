#ifndef NPM_CALIB_OBJECT_CALIB_PANEL_H
#define NPM_CALIB_OBJECT_CALIB_PANEL_H

#include <string>

#include <rviz/panel.h>

class QLabel;
class QLineEdit;
class QPushButton;
class QVBoxLayout;

namespace npm_calib
{

class ObjectCalibPanel : public rviz::Panel
{
  Q_OBJECT

public:
  explicit ObjectCalibPanel(QWidget* parent = 0);

  void save(rviz::Config config) const override;
  void load(const rviz::Config& config) override;

private Q_SLOTS:
  void onSave();
  void onSnap90();
  void onReset();
  void onResetSaved();
  void onZeroTranslation();
  void onZeroRotation();

private:
  void callTrigger(const std::string& service);
  void setStatus(const QString& text, bool ok);

  std::string resolvedNs() const;

  QPushButton* addButton(QVBoxLayout* layout, const QString& text,
                         const char* slot);

  QLineEdit* ns_edit_;
  QLabel* status_;
};

}  // namespace npm_calib

#endif  // NPM_CALIB_OBJECT_CALIB_PANEL_H
